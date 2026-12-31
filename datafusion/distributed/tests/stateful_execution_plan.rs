#[cfg(all(feature = "integration", test))]
mod tests {
    use datafusion::arrow::array::{AsArray, Int32Array};
    use datafusion::arrow::datatypes::{DataType, Field, Int32Type, Schema, SchemaRef};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::arrow::util::pretty::pretty_format_batches;
    use datafusion::common::JoinType;
    use datafusion::common::NullEquality;
    use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
    use datafusion::error::DataFusionError;
    use datafusion::execution::{SendableRecordBatchStream, SessionState, TaskContext};
    use datafusion::physical_expr::expressions::{Column, DynamicFilterPhysicalExpr, lit};
    use datafusion::physical_expr::{
        EquivalenceProperties, LexOrdering, PhysicalExpr, PhysicalSortExpr,
    };
    use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
    use datafusion::physical_plan::empty::EmptyExec;
    use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
    use datafusion::physical_plan::filter::FilterExec;
    use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};
    use datafusion::physical_plan::metrics::{ExecutionPlanMetricsSet, MetricBuilder, MetricsSet};
    use datafusion::physical_plan::sorts::sort::SortExec;
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
    use datafusion::physical_plan::{
        ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan,
        ExecutionPlanProperties, PlanProperties, ReplaceChildrenOptions, execute_stream,
    };
    use datafusion_distributed::test_utils::in_memory_channel_resolver::start_in_memory_context;
    use datafusion_distributed::test_utils::localhost::start_localhost_context;
    use datafusion_distributed::test_utils::mock_exec::MockExec;
    use datafusion_distributed::test_utils::parquet::register_parquet_tables;
    use datafusion_distributed::{
        BroadcastExec, DefaultSessionBuilder, DistributedExec, DistributedExt,
        DistributedMetricsFormat, WorkerQueryContext, assert_snapshot, display_plan_ascii,
        rewrite_distributed_plan_with_dynamic_filters, rewrite_distributed_plan_with_metrics,
    };
    use datafusion_proto::physical_plan::{
        PhysicalExtensionCodec, PhysicalProtoConverterExtension,
    };
    use datafusion_proto::protobuf::proto_error;
    use futures::TryStreamExt;
    use prost::Message;
    use std::fmt::Formatter;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;
    use tokio::task::JoinHandle;
    use tokio_stream::StreamExt;
    use tokio_stream::wrappers::ReceiverStream;

    // This test proves that execution nodes do not get early dropped in the Worker when all the
    // partitions start being consumed.
    //
    // It uses a StatefulPassThroughExec custom node whose execution depends on it not being dropped.
    // The node spawns a background task that collects data from its child DataSourceExec.
    // If the Worker drops the node before the stream ends, this test will fail.
    #[tokio::test]
    async fn stateful_execution_plan() -> Result<(), Box<dyn std::error::Error>> {
        async fn build_state(ctx: WorkerQueryContext) -> Result<SessionState, DataFusionError> {
            Ok(ctx
                .builder
                .with_distributed_user_codec(PassThroughExecCodec)
                .build())
        }

        let (mut ctx_distributed, _guard, _) = start_localhost_context(3, build_state).await;
        ctx_distributed.set_distributed_user_codec(PassThroughExecCodec);
        register_parquet_tables(&ctx_distributed).await?;

        let query = r#"SELECT "MinTemp", "RainToday" FROM weather WHERE "MinTemp" > 20.0 ORDER BY "MinTemp" DESC"#;

        let df_distributed = ctx_distributed.sql(query).await?;
        let plan = df_distributed.create_physical_plan().await?;

        let transformed = plan.transform_up(|plan| {
            if plan.children().is_empty() {
                return Ok(Transformed::yes(Arc::new(StatefulPassThroughExec::new(
                    plan,
                ))));
            }
            Ok(Transformed::no(plan))
        })?;
        let plan = transformed.data;

        let plan_str = display_plan_ascii(plan.as_ref(), false);

        assert_snapshot!(plan_str,
            @"
        ┌───── DistributedExec
        │ SortPreservingMergeExec: [MinTemp@0 DESC]
        │   [Stage 1] => NetworkCoalesceExec: output_partitions=9, input_tasks=3
        └──────────────────────────────────────────────────
          ┌───── Stage 1 ── tasks=3, partitions=9
          │ SortExec: expr=[MinTemp@0 DESC], preserve_partitioning=[true]
          │   FilterExec: MinTemp@0 > 20
          │     StatefulPassThroughExec
          │       DistributedLeafExec:
          │         t0: DataSourceExec: file_groups={3 groups: [[/testdata/weather/result-000000.parquet:<int>..<int>], [/testdata/weather/result-000000.parquet:<int>..<int>, /testdata/weather/result-000001.parquet:<int>..<int>], [/testdata/weather/result-000002.parquet:<int>..<int>]]}, projection=[MinTemp, RainToday], file_type=parquet, predicate=MinTemp@0 > 20, pruning_predicate=MinTemp_null_count@1 != row_count@2 AND MinTemp_max@0 > 20, required_guarantees=[]
          │         t1: DataSourceExec: file_groups={3 groups: [[/testdata/weather/result-000000.parquet:<int>..<int>], [/testdata/weather/result-000001.parquet:<int>..<int>], [/testdata/weather/result-000002.parquet:<int>..<int>]]}, projection=[MinTemp, RainToday], file_type=parquet, predicate=MinTemp@0 > 20, pruning_predicate=MinTemp_null_count@1 != row_count@2 AND MinTemp_max@0 > 20, required_guarantees=[]
          │         t2: DataSourceExec: file_groups={3 groups: [[/testdata/weather/result-000000.parquet:<int>..<int>], [/testdata/weather/result-000001.parquet:<int>..<int>, /testdata/weather/result-000002.parquet:<int>..<int>], [/testdata/weather/result-000002.parquet:<int>..<int>]]}, projection=[MinTemp, RainToday], file_type=parquet, predicate=MinTemp@0 > 20, pruning_predicate=MinTemp_null_count@1 != row_count@2 AND MinTemp_max@0 > 20, required_guarantees=[]
          └──────────────────────────────────────────────────
        ",
        );

        let batches_distributed = pretty_format_batches(
            &execute_stream(plan, ctx_distributed.task_ctx())?
                .try_collect::<Vec<_>>()
                .await?,
        )?;

        // Verify that the stateful execution completes successfully
        assert!(!batches_distributed.to_string().is_empty());

        Ok(())
    }

    // Verifies that `DistributedExec` drops Stage 0 (`head_stage`) as soon as the output stream
    // finishes, releasing Stage 0 `HashJoinExec` `CollectLeft` build-side `MemoryReservation`s
    // while keeping snapshotted Stage 0 metrics available for `rewrite_distributed_plan_with_metrics`.
    #[tokio::test]
    async fn head_stage_releases_hash_join_memory_on_completion()
    -> Result<(), Box<dyn std::error::Error>> {
        let ctx = start_in_memory_context(1, DefaultSessionBuilder).await;
        let (schema, batch) = id_batch(1024)?;

        let build_input = Arc::new(MockExec::new(vec![Ok(batch.clone())], Arc::clone(&schema)));
        let probe_input = Arc::new(MockExec::new(vec![Ok(batch)], Arc::clone(&schema)));
        let populated_join = collect_left_id_join(build_input, probe_input)?;
        let dist_plan: Arc<dyn ExecutionPlan> =
            Arc::new(DistributedExec::new(populated_join).with_metrics_collection(true));

        let task_ctx = ctx.task_ctx();
        let results = execute_stream(Arc::clone(&dist_plan), Arc::clone(&task_ctx))?
            .try_collect::<Vec<_>>()
            .await?;
        assert_eq!(results.iter().map(|b| b.num_rows()).sum::<usize>(), 1024);
        assert_eq!(
            task_ctx.memory_pool().reserved(),
            0,
            "Stage 0 HashJoinExec MemoryReservation must be released when stream completes"
        );

        let rewritten = rewrite_distributed_plan_with_metrics(
            Arc::clone(&dist_plan),
            DistributedMetricsFormat::Aggregated,
        )
        .await?;
        assert!(rewritten.children()[0].metrics().is_some());

        Ok(())
    }

    // Verifies that when an outer Stage 0 `CollectLeft` `HashJoinExec` short-circuits on an empty
    // build side (0 rows) without polling its right input (an inner `CollectLeft` `HashJoinExec`
    // over `BroadcastExec` and `StatefulPassThroughExec`), completing the `DistributedExec` stream
    // leaves `base_plan` unmutated and immediately drops `head_stage`'s `OnceAsync` and
    // `BroadcastExec` queues so the unpolled inner build task exits.
    #[tokio::test]
    async fn head_stage_drops_unpolled_short_circuited_streams_on_completion()
    -> Result<(), Box<dyn std::error::Error>> {
        let ctx = start_in_memory_context(1, DefaultSessionBuilder).await;
        let (schema, batch) = id_batch(1024)?;

        let empty_outer_left: Arc<dyn ExecutionPlan> =
            Arc::new(CoalescePartitionsExec::new(Arc::new(BroadcastExec::new(
                Arc::new(EmptyExec::new(Arc::clone(&schema))),
                1,
            ))));
        // Emit 2 batches through a capacity-1 channel in `StatefulPassThroughExec` so the
        // spawned producer task blocks on the second batch until `rx` is dropped.
        let inner_build_source = Arc::new(StatefulPassThroughExec::new(Arc::new(
            MockExec::new(
                vec![Ok(batch.clone()), Ok(batch.clone())],
                Arc::clone(&schema),
            )
            .with_use_task(true),
        )));
        let inner_left: Arc<dyn ExecutionPlan> = Arc::new(CoalescePartitionsExec::new(Arc::new(
            BroadcastExec::new(Arc::clone(&inner_build_source) as Arc<dyn ExecutionPlan>, 1),
        )));
        let inner_right: Arc<dyn ExecutionPlan> =
            Arc::new(MockExec::new(vec![Ok(batch)], Arc::clone(&schema)));
        let inner_join = collect_left_id_join(inner_left, inner_right)?;
        let outer_join = collect_left_id_join(empty_outer_left, inner_join)?;

        let short_circuit_plan: Arc<dyn ExecutionPlan> =
            Arc::new(DistributedExec::new(outer_join).with_metrics_collection(true));
        let short_circuit_results =
            execute_stream(Arc::clone(&short_circuit_plan), ctx.task_ctx())?
                .try_collect::<Vec<_>>()
                .await?;
        assert!(short_circuit_results.is_empty());

        // `base_plan`'s node must never have been executed directly, while the isolated
        // `head_stage` copy must have spawned its background task and then dropped its receiver
        // on completion so the task exits immediately while `short_circuit_plan` is still alive.
        assert!(!inner_build_source.was_executed());
        let handles = inner_build_source.take_spawned_tasks();
        assert_eq!(handles.len(), 1);
        for handle in handles {
            tokio::time::timeout(Duration::from_secs(5), handle).await??;
        }

        let rewritten = rewrite_distributed_plan_with_metrics(
            Arc::clone(&short_circuit_plan),
            DistributedMetricsFormat::PerTask,
        )
        .await?;
        assert!(rewritten.children()[0].metrics().is_some());

        Ok(())
    }

    // Verifies that isolating Stage 0 (`head_stage`) preserves a transparent wrapper whose
    // `downcast_delegate()` points to a TopK `SortExec` during execution instead of rebuilding it
    // as a bare `SortExec`, invokes its `reset_state()`, and keeps dynamic-filter display and
    // metrics rewriting aligned with `plan_for_viz`.
    #[tokio::test]
    async fn head_stage_preserves_downcast_delegating_sort_wrapper()
    -> Result<(), Box<dyn std::error::Error>> {
        let ctx = start_in_memory_context(1, DefaultSessionBuilder).await;
        let (schema, batch) = id_batch_from_values(vec![4, 1, 3, 0, 2])?;
        let input: Arc<dyn ExecutionPlan> = Arc::new(MockExec::new(vec![Ok(batch)], schema));
        let sort: Arc<dyn ExecutionPlan> =
            Arc::new(SortExec::new(id_asc_ordering(), input).with_fetch(Some(3)));
        let wrapper = Arc::new(DelegatingSortExec::new(sort));
        let wrapper_plan = Arc::clone(&wrapper) as Arc<dyn ExecutionPlan>;
        assert!(wrapper_plan.is::<SortExec>());

        let dist_plan: Arc<dyn ExecutionPlan> = Arc::new(
            DistributedExec::new(wrapper_plan)
                .with_metrics_collection(true)
                .with_dynamic_filter_collection(true),
        );

        let task_ctx = ctx.task_ctx();
        let results = execute_stream(Arc::clone(&dist_plan), Arc::clone(&task_ctx))?
            .try_collect::<Vec<_>>()
            .await?;
        assert_eq!(collect_ids(&results), vec![0, 1, 2]);
        assert!(!wrapper.was_executed());
        assert_eq!(wrapper.reset_count(), 1);

        let rewritten =
            rewrite_distributed_plan_with_dynamic_filters(Arc::clone(&dist_plan), &task_ctx)
                .await?;
        let rewritten =
            rewrite_distributed_plan_with_metrics(rewritten, DistributedMetricsFormat::Aggregated)
                .await?;
        let head = &rewritten.children()[0];
        assert_eq!(head.children().len(), 1);
        assert_eq!(
            head.metrics()
                .and_then(|m| m.sum_by_name("wrapper_executions"))
                .map(|v| v.as_usize()),
            Some(1)
        );

        Ok(())
    }

    // Verifies that a concrete (non-delegating) TopK `SortExec` in Stage 0 still preserves its
    // shared `DynamicFilterPhysicalExpr` across state isolation so a downstream `FilterExec` in
    // the same stage prunes subsequent batches with the tightened bound.
    #[tokio::test]
    async fn head_stage_preserves_bare_topk_sort_dynamic_filter()
    -> Result<(), Box<dyn std::error::Error>> {
        let ctx = start_in_memory_context(1, DefaultSessionBuilder).await;
        let (schema, first_batch) = id_batch_from_values(vec![2, 0, 1])?;
        let (_, second_batch) = id_batch_from_values(vec![10, 20, 30])?;
        let input: Arc<dyn ExecutionPlan> = Arc::new(MockExec::new(
            vec![Ok(first_batch), Ok(second_batch)],
            schema,
        ));

        let sort: Arc<dyn ExecutionPlan> =
            Arc::new(SortExec::new(id_asc_ordering(), Arc::clone(&input)).with_fetch(Some(2)));
        let df_expr = sort
            .dynamic_expressions_produced()
            .into_iter()
            .next()
            .expect("TopK SortExec produces a dynamic filter");
        // Emit the 3-row first batch immediately so `SortExec` tightens the filter before
        // `FilterExec` evaluates the second batch.
        let filtered: Arc<dyn ExecutionPlan> =
            Arc::new(FilterExec::try_new(Arc::clone(&df_expr), input)?.with_batch_size(3)?);
        let sort = sort.replace_children(
            vec![filtered],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )?;

        let dist_plan: Arc<dyn ExecutionPlan> =
            Arc::new(DistributedExec::new(sort).with_metrics_collection(true));
        let results = execute_stream(Arc::clone(&dist_plan), ctx.task_ctx())?
            .try_collect::<Vec<_>>()
            .await?;
        assert_eq!(collect_ids(&results), vec![0, 1]);

        let df = df_expr
            .downcast_ref::<DynamicFilterPhysicalExpr>()
            .expect("SortExec dynamic expression is a DynamicFilterPhysicalExpr");
        assert_ne!(
            df.current()?.to_string(),
            lit(true).to_string(),
            "bare TopK SortExec must update the shared dynamic filter held by its input"
        );

        let rewritten =
            rewrite_distributed_plan_with_metrics(dist_plan, DistributedMetricsFormat::Aggregated)
                .await?;
        let filter_node = &rewritten.children()[0].children()[0];
        assert_eq!(
            filter_node.metrics().and_then(|m| m.output_rows()),
            Some(3),
            "FilterExec should prune the second batch using the tightened TopK dynamic filter"
        );

        Ok(())
    }

    fn id_batch(num_rows: i32) -> Result<(SchemaRef, RecordBatch), DataFusionError> {
        id_batch_from_values((0..num_rows).collect())
    }

    fn id_batch_from_values(values: Vec<i32>) -> Result<(SchemaRef, RecordBatch), DataFusionError> {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int32Array::from(values))],
        )?;
        Ok((schema, batch))
    }

    fn id_asc_ordering() -> LexOrdering {
        LexOrdering::new(vec![PhysicalSortExpr::new_default(Arc::new(Column::new(
            "id", 0,
        )))])
        .expect("non-empty ordering")
    }

    fn collect_ids(batches: &[RecordBatch]) -> Vec<i32> {
        batches
            .iter()
            .flat_map(|batch| batch.column(0).as_primitive::<Int32Type>().values().iter())
            .copied()
            .collect()
    }

    fn collect_left_id_join(
        left: Arc<dyn ExecutionPlan>,
        right: Arc<dyn ExecutionPlan>,
    ) -> Result<Arc<dyn ExecutionPlan>, DataFusionError> {
        let join_on = vec![(
            Arc::new(Column::new("id", 0)) as Arc<dyn PhysicalExpr>,
            Arc::new(Column::new("id", 0)) as Arc<dyn PhysicalExpr>,
        )];
        Ok(Arc::new(HashJoinExec::try_new(
            left,
            right,
            join_on,
            None,
            &JoinType::Inner,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            false,
        )?))
    }

    /// A stateful execution plan that wraps a child and spawns a background task
    /// to manage the stream collection. This tests that the node doesn't get
    /// dropped prematurely during distributed execution, and that isolated stage
    /// copies release their streams when the stage finishes.
    #[derive(Debug)]
    pub struct StatefulPassThroughExec {
        plan_properties: Arc<PlanProperties>,
        child: Arc<dyn ExecutionPlan>,
        executed: AtomicBool,
        spawned_tasks: Arc<Mutex<Vec<JoinHandle<()>>>>,
    }

    impl StatefulPassThroughExec {
        fn new(child: Arc<dyn ExecutionPlan>) -> Self {
            Self::with_shared_tasks(child, Arc::new(Mutex::new(Vec::new())))
        }

        fn with_shared_tasks(
            child: Arc<dyn ExecutionPlan>,
            spawned_tasks: Arc<Mutex<Vec<JoinHandle<()>>>>,
        ) -> Self {
            let plan_properties = Arc::new(PlanProperties::new(
                EquivalenceProperties::new(child.schema()),
                child.output_partitioning().clone(),
                EmissionType::Incremental,
                Boundedness::Bounded,
            ));
            Self {
                plan_properties,
                child,
                executed: AtomicBool::new(false),
                spawned_tasks,
            }
        }

        fn was_executed(&self) -> bool {
            self.executed.load(Ordering::SeqCst)
        }

        fn take_spawned_tasks(&self) -> Vec<JoinHandle<()>> {
            std::mem::take(&mut *self.spawned_tasks.lock().unwrap())
        }
    }

    impl DisplayAs for StatefulPassThroughExec {
        fn fmt_as(&self, _: DisplayFormatType, f: &mut Formatter) -> std::fmt::Result {
            write!(f, "StatefulPassThroughExec")
        }
    }

    impl ExecutionPlan for StatefulPassThroughExec {
        fn name(&self) -> &str {
            "StatefulPassThroughExec"
        }

        fn properties(&self) -> &Arc<PlanProperties> {
            &self.plan_properties
        }

        fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
            vec![&self.child]
        }

        fn apply_expressions(
            &self,
            _f: &mut dyn FnMut(
                &Arc<dyn PhysicalExpr>,
            ) -> datafusion::common::Result<TreeNodeRecursion>,
        ) -> datafusion::common::Result<TreeNodeRecursion> {
            Ok(TreeNodeRecursion::Continue)
        }

        fn with_new_children(
            self: Arc<Self>,
            children: Vec<Arc<dyn ExecutionPlan>>,
        ) -> datafusion::common::Result<Arc<dyn ExecutionPlan>> {
            Ok(Arc::new(StatefulPassThroughExec::new(children[0].clone())))
        }

        fn reset_state(self: Arc<Self>) -> datafusion::common::Result<Arc<dyn ExecutionPlan>> {
            Ok(Arc::new(StatefulPassThroughExec::with_shared_tasks(
                Arc::clone(&self.child),
                Arc::clone(&self.spawned_tasks),
            )))
        }

        fn execute(
            &self,
            partition: usize,
            context: Arc<TaskContext>,
        ) -> datafusion::common::Result<SendableRecordBatchStream> {
            self.executed.store(true, Ordering::SeqCst);
            let (tx, rx) = tokio::sync::mpsc::channel(1);
            // Spawn a background task to demonstrate stateful behavior
            let mut stream = self.child.execute(partition, context)?;

            #[allow(clippy::disallowed_methods)]
            let handle = tokio::spawn(async move {
                // Simulate some background work
                while let Some(batch) = stream.next().await {
                    if tx.send(batch).await.is_err() {
                        return;
                    }
                }
            });
            self.spawned_tasks.lock().unwrap().push(handle);

            Ok(Box::pin(RecordBatchStreamAdapter::new(
                self.schema(),
                ReceiverStream::new(rx),
            )))
        }
    }

    #[derive(Debug)]
    struct PassThroughExecCodec;

    #[derive(Clone, PartialEq, ::prost::Message)]
    struct PassThroughExecProto {
        // Empty - we'll handle the child through normal codec mechanisms
    }

    impl PhysicalExtensionCodec for PassThroughExecCodec {
        fn try_decode(
            &self,
            buf: &[u8],
            inputs: &[Arc<dyn ExecutionPlan>],
            _ctx: &TaskContext,
            _proto_converter: &dyn PhysicalProtoConverterExtension,
        ) -> datafusion::common::Result<Arc<dyn ExecutionPlan>> {
            let _node =
                PassThroughExecProto::decode(buf).map_err(|err| proto_error(format!("{err}")))?;

            if inputs.len() != 1 {
                return Err(proto_error(format!(
                    "StatefulPassThroughExec expects exactly one child, got {}",
                    inputs.len()
                )));
            }

            Ok(Arc::new(StatefulPassThroughExec::new(inputs[0].clone())))
        }

        fn try_encode(
            &self,
            node: Arc<dyn ExecutionPlan>,
            buf: &mut Vec<u8>,
            _proto_converter: &dyn PhysicalProtoConverterExtension,
        ) -> datafusion::common::Result<()> {
            let Some(_plan) = node.downcast_ref::<StatefulPassThroughExec>() else {
                return Err(proto_error(format!(
                    "Expected plan to be of type StatefulPassThroughExec, but was {}",
                    node.name()
                )));
            };
            PassThroughExecProto {}
                .encode(buf)
                .map_err(|err| proto_error(format!("{err}")))
        }
    }

    /// A transparent wrapper that delegates its downcast identity, children, and dynamic
    /// filter metadata to an inner `SortExec` while tracking `reset_state()` calls and
    /// recording a custom execution metric.
    #[derive(Debug)]
    struct DelegatingSortExec {
        inner: Arc<dyn ExecutionPlan>,
        executed: AtomicBool,
        resets: Arc<AtomicUsize>,
        metrics: ExecutionPlanMetricsSet,
    }

    impl DelegatingSortExec {
        fn new(inner: Arc<dyn ExecutionPlan>) -> Self {
            Self {
                inner,
                executed: AtomicBool::new(false),
                resets: Arc::new(AtomicUsize::new(0)),
                metrics: ExecutionPlanMetricsSet::new(),
            }
        }

        fn with_inner(&self, inner: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
            Arc::new(Self {
                inner,
                executed: AtomicBool::new(false),
                resets: Arc::clone(&self.resets),
                metrics: ExecutionPlanMetricsSet::new(),
            })
        }

        fn was_executed(&self) -> bool {
            self.executed.load(Ordering::SeqCst)
        }

        fn reset_count(&self) -> usize {
            self.resets.load(Ordering::SeqCst)
        }
    }

    impl DisplayAs for DelegatingSortExec {
        fn fmt_as(&self, t: DisplayFormatType, f: &mut Formatter) -> std::fmt::Result {
            self.inner.fmt_as(t, f)
        }
    }

    impl ExecutionPlan for DelegatingSortExec {
        fn name(&self) -> &str {
            self.inner.name()
        }

        fn downcast_delegate(&self) -> Option<&dyn ExecutionPlan> {
            Some(self.inner.as_ref())
        }

        fn properties(&self) -> &Arc<PlanProperties> {
            self.inner.properties()
        }

        fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
            self.inner.children()
        }

        fn apply_expressions(
            &self,
            f: &mut dyn FnMut(
                &Arc<dyn PhysicalExpr>,
            ) -> datafusion::common::Result<TreeNodeRecursion>,
        ) -> datafusion::common::Result<TreeNodeRecursion> {
            self.inner.apply_expressions(f)
        }

        fn dynamic_expressions_produced(&self) -> Vec<Arc<dyn PhysicalExpr>> {
            self.inner.dynamic_expressions_produced()
        }

        fn replace_children(
            self: Arc<Self>,
            children: Vec<Arc<dyn ExecutionPlan>>,
            options: ReplaceChildrenOptions,
        ) -> datafusion::common::Result<Arc<dyn ExecutionPlan>> {
            let inner = Arc::clone(&self.inner).replace_children(children, options)?;
            Ok(self.with_inner(inner))
        }

        fn with_new_children(
            self: Arc<Self>,
            children: Vec<Arc<dyn ExecutionPlan>>,
        ) -> datafusion::common::Result<Arc<dyn ExecutionPlan>> {
            self.replace_children(
                children,
                ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
            )
        }

        fn reset_state(self: Arc<Self>) -> datafusion::common::Result<Arc<dyn ExecutionPlan>> {
            self.resets.fetch_add(1, Ordering::SeqCst);
            let inner = Arc::clone(&self.inner).reset_state()?;
            Ok(self.with_inner(inner))
        }

        fn execute(
            &self,
            partition: usize,
            context: Arc<TaskContext>,
        ) -> datafusion::common::Result<SendableRecordBatchStream> {
            self.executed.store(true, Ordering::SeqCst);
            MetricBuilder::new(&self.metrics)
                .global_counter("wrapper_executions")
                .add(1);
            self.inner.execute(partition, context)
        }

        fn metrics(&self) -> Option<MetricsSet> {
            Some(self.metrics.clone_inner())
        }
    }
}
