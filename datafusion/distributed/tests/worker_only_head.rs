//! End-to-end tests for static planning and execution when a head stage holds a
//! [`DistributedLeafExec`] marked with [`DistributedLeafExec::with_worker_only_original`].

#[cfg(all(feature = "integration", test))]
mod tests {
    use async_trait::async_trait;
    use datafusion::arrow::array::{Int32Array, Int64Array};
    use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::catalog::{Session, TableProvider};
    use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
    use datafusion::common::{JoinType, NullEquality, Result, exec_err, not_impl_err};
    use datafusion::datasource::TableType;
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::execution::session_state::SessionStateBuilder;
    use datafusion::execution::{SendableRecordBatchStream, TaskContext};
    use datafusion::physical_expr::expressions::Column;
    use datafusion::physical_expr::{
        EquivalenceProperties, LexOrdering, Partitioning, PhysicalExpr, PhysicalSortExpr,
    };
    use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
    use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
    use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};
    use datafusion::physical_plan::sorts::sort::SortExec;
    use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
    use datafusion::physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, PlanProperties,
        collect,
    };
    use datafusion::prelude::{Expr, SessionConfig, SessionContext};
    use datafusion_distributed::test_utils::in_memory_channel_resolver::{
        InMemoryChannelResolver, InMemoryWorkerResolver,
    };
    use datafusion_distributed::{
        BroadcastExec, DefaultSessionBuilder, DesiredTaskCountEvent, DesiredTaskCountEventResponse,
        DistributedExec, DistributedExt, DistributedLeafExec, NetworkBoundary,
        NetworkBroadcastExec, NetworkCoalesceExec, ScaleUpLeafNodeEvent,
        ScaleUpLeafNodeEventResponse, SessionStateBuilderExt, create_distributed_plan,
    };
    use futures::stream;
    use std::fmt::Formatter;
    use std::sync::Arc;

    #[tokio::test]
    async fn worker_only_head_without_boundaries_runs_on_worker() -> Result<()> {
        let ctx = SessionContext::from(
            in_memory_session_builder(SessionConfig::new().with_target_partitions(1), 2).build(),
        );

        let plan: Arc<dyn ExecutionPlan> = Arc::new(TestLeafExec::new("v", vec![1, 2, 3], 1, true));
        let distributed = create_distributed_plan(plan, &ctx.state()).await?;
        assert!(distributed.is::<DistributedExec>());
        assert_eq!(distributed.output_partitioning().partition_count(), 1);
        let nc = first_node::<NetworkCoalesceExec>(&distributed).expect("worker stage");
        assert_eq!(nc.input_stage().task_count(), 1);

        let mut rows = collect_i32(distributed, &ctx).await?;
        rows.sort_unstable();
        assert_eq!(rows, vec![1, 2, 3]);
        Ok(())
    }

    #[tokio::test]
    async fn worker_only_head_after_elided_coalesce_runs_on_worker() -> Result<()> {
        let ctx = SessionContext::from(
            in_memory_session_builder(SessionConfig::new().with_target_partitions(1), 2).build(),
        );

        let plan: Arc<dyn ExecutionPlan> = Arc::new(CoalescePartitionsExec::new(Arc::new(
            TestLeafExec::new("v", vec![1, 2, 3], 1, true),
        )));
        let distributed = create_distributed_plan(plan, &ctx.state()).await?;
        assert!(distributed.is::<DistributedExec>());
        assert_eq!(distributed.output_partitioning().partition_count(), 1);
        let nc = first_node::<NetworkCoalesceExec>(&distributed).expect("worker stage");
        assert_eq!(nc.input_stage().task_count(), 1);

        let mut rows = collect_i32(distributed, &ctx).await?;
        rows.sort_unstable();
        assert_eq!(rows, vec![1, 2, 3]);
        Ok(())
    }

    #[tokio::test]
    async fn worker_only_head_after_elided_broadcast_runs_on_worker() -> Result<()> {
        let ctx = SessionContext::from(
            in_memory_session_builder(SessionConfig::new().with_target_partitions(1), 2)
                .with_distributed_broadcast_joins(true)?
                .build(),
        );

        let join = collect_left_inner_join(
            Arc::new(TestLeafExec::new("l", vec![1, 2, 3], 1, true)),
            Arc::new(TestLeafExec::new("r", vec![1, 2, 3], 1, true)),
        );
        let distributed = create_distributed_plan(join, &ctx.state()).await?;
        assert!(distributed.is::<DistributedExec>());
        assert_eq!(distributed.output_partitioning().partition_count(), 1);
        let nc = first_node::<NetworkCoalesceExec>(&distributed).expect("worker stage");
        assert_eq!(nc.input_stage().task_count(), 1);
        assert!(
            !distributed.exists(|node| Ok(node.is::<NetworkBroadcastExec>()))?,
            "1-to-1 NetworkBroadcastExec should be elided"
        );

        let mut rows = collect_i32(distributed, &ctx).await?;
        rows.sort_unstable();
        assert_eq!(rows, vec![1, 2, 3]);
        Ok(())
    }

    #[tokio::test]
    async fn worker_only_head_with_multiple_task_variants_preserves_all_tasks() -> Result<()> {
        let ctx = SessionContext::from(
            in_memory_session_builder(SessionConfig::new().with_target_partitions(1), 3).build(),
        );

        let plan: Arc<dyn ExecutionPlan> =
            Arc::new(TestLeafExec::new("v", vec![10, 20, 30], 3, true));
        let distributed = create_distributed_plan(plan, &ctx.state()).await?;
        assert!(distributed.is::<DistributedExec>());
        assert_eq!(distributed.output_partitioning().partition_count(), 1);
        assert!(distributed.children()[0].is::<CoalescePartitionsExec>());
        let nc = first_node::<NetworkCoalesceExec>(&distributed).expect("multi-task worker stage");
        assert_eq!(nc.input_stage().task_count(), 3);

        let mut rows = collect_i32(distributed, &ctx).await?;
        rows.sort_unstable();
        assert_eq!(rows, vec![10, 20, 30]);
        Ok(())
    }

    #[tokio::test]
    async fn worker_only_multi_task_head_scales_surviving_child_boundary() -> Result<()> {
        let ctx = SessionContext::from(
            in_memory_session_builder(SessionConfig::new().with_target_partitions(1), 3)
                .with_distributed_broadcast_joins(true)?
                .build(),
        );

        let join = collect_left_inner_join(
            Arc::new(TestLeafExec::new("l", vec![10, 20, 30], 1, false)),
            Arc::new(TestLeafExec::new("r", vec![10, 20, 30], 3, true)),
        );
        let distributed = create_distributed_plan(join, &ctx.state()).await?;
        let nc = first_node::<NetworkCoalesceExec>(&distributed).expect("3-task worker stage");
        assert_eq!(nc.input_stage().task_count(), 3);
        let nb = first_node::<NetworkBroadcastExec>(&distributed).expect("1-to-3 child broadcast");
        assert_eq!(nb.input_stage().task_count(), 1);
        let broadcast = nb
            .input_stage()
            .local_plan()
            .expect("local build stage")
            .downcast_ref::<BroadcastExec>()
            .expect("BroadcastExec head");
        assert_eq!(broadcast.consumer_task_count(), 3);

        let mut rows = collect_i32(distributed, &ctx).await?;
        rows.sort_unstable();
        assert_eq!(rows, vec![10, 20, 30]);
        Ok(())
    }

    #[tokio::test]
    async fn non_worker_only_multi_task_head_does_not_elide_worker_only_child() -> Result<()> {
        let ctx = SessionContext::from(
            in_memory_session_builder(SessionConfig::new().with_target_partitions(1), 3)
                .with_distributed_broadcast_joins(true)?
                .build(),
        );

        let join = collect_left_inner_join(
            Arc::new(TestLeafExec::new("l", vec![10, 20, 30], 1, true)),
            Arc::new(TestLeafExec::new("r", vec![10, 20, 30], 3, false)),
        );
        let distributed = create_distributed_plan(join, &ctx.state()).await?;
        assert!(first_node::<NetworkCoalesceExec>(&distributed).is_none());
        let nb = first_node::<NetworkBroadcastExec>(&distributed).expect("1-task worker child");
        assert_eq!(nb.input_stage().task_count(), 1);

        let mut rows = collect_i32(distributed, &ctx).await?;
        rows.sort_unstable();
        assert_eq!(rows, vec![10, 20, 30]);
        Ok(())
    }

    #[tokio::test]
    async fn single_partition_global_aggregate_stays_single_task_for_worker_only_head() -> Result<()>
    {
        let ctx = SessionContext::from(
            in_memory_session_builder(SessionConfig::new().with_target_partitions(1), 3).build(),
        );
        ctx.register_table(
            "worker_only",
            Arc::new(TestLeafTable(TestLeafExec::new(
                "v",
                vec![10, 20, 30],
                3,
                true,
            ))),
        )?;

        let plan = ctx
            .sql("SELECT COUNT(v) FROM worker_only")
            .await?
            .create_physical_plan()
            .await?;
        let nc = first_node::<NetworkCoalesceExec>(&plan).expect("agg worker stage");
        assert_eq!(nc.input_stage().task_count(), 1);

        let batches = collect(plan, ctx.task_ctx()).await?;
        let counts: Vec<i64> = batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .expect("int64 count")
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        assert_eq!(counts, vec![3]);
        Ok(())
    }

    #[tokio::test]
    async fn single_partition_group_by_stays_single_task_for_worker_only_head() -> Result<()> {
        let ctx = SessionContext::from(
            in_memory_session_builder(SessionConfig::new().with_target_partitions(1), 3).build(),
        );
        ctx.register_table(
            "worker_only",
            Arc::new(TestLeafTable(TestLeafExec::new(
                "v",
                vec![1, 2, 1, 2, 1, 2],
                3,
                true,
            ))),
        )?;

        let plan = ctx
            .sql("SELECT v, COUNT(v) FROM worker_only GROUP BY v")
            .await?
            .create_physical_plan()
            .await?;
        let nc = first_node::<NetworkCoalesceExec>(&plan).expect("group-by worker stage");
        assert_eq!(nc.input_stage().task_count(), 1);

        let batches = collect(plan, ctx.task_ctx()).await?;
        let mut groups: Vec<(i32, i64)> = batches
            .iter()
            .flat_map(|b| {
                let keys = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
                let cnts = b.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
                (0..b.num_rows())
                    .map(|i| (keys.value(i), cnts.value(i)))
                    .collect::<Vec<_>>()
            })
            .collect();
        groups.sort_unstable();
        assert_eq!(groups, vec![(1, 3), (2, 3)]);
        Ok(())
    }

    #[tokio::test]
    async fn ordered_multi_task_worker_only_head_uses_sort_preserving_merge() -> Result<()> {
        let ctx = SessionContext::from(
            in_memory_session_builder(SessionConfig::new().with_target_partitions(1), 3).build(),
        );

        let leaf: Arc<dyn ExecutionPlan> =
            Arc::new(TestLeafExec::new("v", vec![5, 2, 6, 1, 4, 3], 3, true));
        let ordering = LexOrdering::new(vec![PhysicalSortExpr::new_default(Arc::new(
            Column::new("v", 0),
        ))])
        .expect("non-empty ordering");
        let sorted: Arc<dyn ExecutionPlan> =
            Arc::new(SortExec::new(ordering, leaf).with_preserve_partitioning(true));

        let distributed = create_distributed_plan(sorted, &ctx.state()).await?;
        assert!(distributed.children()[0].is::<SortPreservingMergeExec>());
        let nc = first_node::<NetworkCoalesceExec>(&distributed).expect("sorted worker stage");
        assert_eq!(nc.input_stage().task_count(), 3);

        assert_eq!(
            collect_i32(distributed, &ctx).await?,
            vec![1, 2, 3, 4, 5, 6]
        );
        Ok(())
    }

    #[tokio::test]
    async fn prepare_static_plan_rejects_mismatched_leaf_variant_count() -> Result<()> {
        let ctx = SessionContext::from(
            in_memory_session_builder(SessionConfig::new().with_target_partitions(1), 2).build(),
        );
        let original: Arc<dyn ExecutionPlan> =
            Arc::new(TestLeafExec::new("v", vec![1, 2], 1, true));
        let schema = original.schema();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int32Array::from(vec![1, 2]))],
        )?;
        let variant = MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None)?
            as Arc<dyn ExecutionPlan>;
        let leaf: Arc<dyn ExecutionPlan> = Arc::new(
            DistributedLeafExec::try_new(original, [variant])?.with_worker_only_original(),
        );
        let stage_plan: Arc<dyn ExecutionPlan> =
            Arc::new(NetworkCoalesceExec::try_new(leaf, 2, 1)?);
        let plan: Arc<dyn ExecutionPlan> = Arc::new(DistributedExec::new(Arc::new(
            CoalescePartitionsExec::new(stage_plan),
        )));

        let err = collect(plan, ctx.task_ctx())
            .await
            .expect_err("mismatched variant count must fail before launching stage");
        assert!(
            err.to_string()
                .contains("DistributedLeafExec has 1 task variants, but stage expects 2 tasks"),
            "unexpected error: {err}"
        );
        Ok(())
    }

    // --- Test fixtures and observation helpers ---

    fn in_memory_session_builder(config: SessionConfig, num_workers: usize) -> SessionStateBuilder {
        SessionStateBuilder::new()
            .with_default_features()
            .with_config(config)
            .with_distributed_planner()
            .with_distributed_worker_resolver(InMemoryWorkerResolver::new(num_workers))
            .with_distributed_channel_resolver(InMemoryChannelResolver::from_session_builder(
                DefaultSessionBuilder,
            ))
            .with_distributed_desired_task_count_handler(|ev: DesiredTaskCountEvent| {
                ev.plan
                    .downcast_ref::<TestLeafExec>()
                    .map(|leaf| Ok(DesiredTaskCountEventResponse::soft(leaf.desired_tasks)))
            })
            .with_distributed_scale_up_leaf_node_handler(scale_up_test_leaf)
    }

    fn scale_up_test_leaf(
        ev: ScaleUpLeafNodeEvent,
    ) -> Option<Result<ScaleUpLeafNodeEventResponse>> {
        let leaf = ev.plan.downcast_ref::<TestLeafExec>()?;
        let schema = leaf.schema();
        let variants = (0..ev.task_count)
            .map(|task_i| {
                let shard: Vec<i32> = leaf
                    .values
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, &val)| (idx % ev.task_count == task_i).then_some(val))
                    .collect();
                let batch = RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![Arc::new(Int32Array::from(shard))],
                )?;
                Ok(
                    MemorySourceConfig::try_new_exec(&[vec![batch]], Arc::clone(&schema), None)?
                        as Arc<dyn ExecutionPlan>,
                )
            })
            .collect::<Result<Vec<_>>>();
        Some(variants.and_then(|variants| {
            let distributed = DistributedLeafExec::try_new(Arc::clone(ev.plan), variants)?;
            let distributed = if leaf.worker_only {
                distributed.with_worker_only_original()
            } else {
                distributed
            };
            Ok(ScaleUpLeafNodeEventResponse::new(Arc::new(distributed)))
        }))
    }

    async fn collect_i32(plan: Arc<dyn ExecutionPlan>, ctx: &SessionContext) -> Result<Vec<i32>> {
        let batches = collect(plan, ctx.task_ctx()).await?;
        Ok(batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .expect("int32 column")
                    .values()
                    .iter()
                    .copied()
            })
            .collect())
    }

    fn first_node<T: ExecutionPlan + Clone + 'static>(plan: &Arc<dyn ExecutionPlan>) -> Option<T> {
        let mut found = None;
        plan.apply(|node| {
            if let Some(matched) = node.downcast_ref::<T>() {
                found = Some(matched.clone());
                return Ok(TreeNodeRecursion::Stop);
            }
            Ok(TreeNodeRecursion::Continue)
        })
        .expect("traversal cannot fail");
        found
    }

    fn collect_left_inner_join(
        left: Arc<dyn ExecutionPlan>,
        right: Arc<dyn ExecutionPlan>,
    ) -> Arc<dyn ExecutionPlan> {
        Arc::new(
            HashJoinExec::try_new(
                left,
                right,
                vec![(
                    Arc::new(Column::new("l", 0)) as Arc<dyn PhysicalExpr>,
                    Arc::new(Column::new("r", 0)) as Arc<dyn PhysicalExpr>,
                )],
                None,
                &JoinType::Inner,
                None,
                PartitionMode::CollectLeft,
                NullEquality::NullEqualsNothing,
                false,
            )
            .expect("valid hash join"),
        )
    }

    #[derive(Debug, Clone)]
    struct TestLeafExec {
        values: Vec<i32>,
        desired_tasks: usize,
        worker_only: bool,
        properties: Arc<PlanProperties>,
    }

    impl TestLeafExec {
        fn new(col: &str, values: Vec<i32>, desired_tasks: usize, worker_only: bool) -> Self {
            let schema = Arc::new(Schema::new(vec![Field::new(col, DataType::Int32, false)]));
            let properties = Arc::new(PlanProperties::new(
                EquivalenceProperties::new(schema),
                Partitioning::UnknownPartitioning(1),
                EmissionType::Incremental,
                Boundedness::Bounded,
            ));
            Self {
                values,
                desired_tasks,
                worker_only,
                properties,
            }
        }
    }

    impl DisplayAs for TestLeafExec {
        fn fmt_as(&self, _t: DisplayFormatType, f: &mut Formatter) -> std::fmt::Result {
            write!(
                f,
                "TestLeafExec: desired_tasks={}, worker_only={}",
                self.desired_tasks, self.worker_only
            )
        }
    }

    impl ExecutionPlan for TestLeafExec {
        fn name(&self) -> &str {
            "TestLeafExec"
        }
        fn properties(&self) -> &Arc<PlanProperties> {
            &self.properties
        }
        fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
            vec![]
        }
        fn apply_expressions(
            &self,
            _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
        ) -> Result<TreeNodeRecursion> {
            Ok(TreeNodeRecursion::Continue)
        }
        fn with_new_children(
            self: Arc<Self>,
            children: Vec<Arc<dyn ExecutionPlan>>,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            if !children.is_empty() {
                return not_impl_err!("TestLeafExec does not accept children");
            }
            Ok(self)
        }
        fn execute(
            &self,
            partition: usize,
            _context: Arc<TaskContext>,
        ) -> Result<SendableRecordBatchStream> {
            if partition != 0 {
                return exec_err!("TestLeafExec only has partition 0, got {partition}");
            }
            if self.worker_only {
                return exec_err!("coordinator must not execute worker-only original");
            }
            let schema = self.schema();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(Int32Array::from(self.values.clone()))],
            )?;
            Ok(Box::pin(RecordBatchStreamAdapter::new(
                schema,
                stream::iter(vec![Ok(batch)]),
            )))
        }
    }

    #[derive(Debug)]
    struct TestLeafTable(TestLeafExec);

    #[async_trait]
    impl TableProvider for TestLeafTable {
        fn schema(&self) -> SchemaRef {
            self.0.schema()
        }
        fn table_type(&self) -> TableType {
            TableType::Base
        }
        async fn scan(
            &self,
            _state: &dyn Session,
            projection: Option<&[usize]>,
            _filters: &[Expr],
            _limit: Option<usize>,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            assert!(projection.is_none() || projection == Some(&[0]));
            Ok(Arc::new(self.0.clone()))
        }
    }
}
