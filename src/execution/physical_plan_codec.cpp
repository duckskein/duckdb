#include "duckdb/execution/physical_plan_codec.hpp"

#include "duckdb/catalog/catalog_entry/copy_function_catalog_entry.hpp"
#include "duckdb/common/error_data.hpp"
#include "duckdb/common/map.hpp"
#include "duckdb/common/multi_file/table_function_multi_file.hpp"
#include "duckdb/common/serializer/binary_deserializer.hpp"
#include "duckdb/common/serializer/binary_serializer.hpp"
#include "duckdb/common/serializer/memory_stream.hpp"
#include "duckdb/execution/operator/aggregate/physical_hash_aggregate.hpp"
#include "duckdb/execution/operator/aggregate/physical_limited_distinct.hpp"
#include "duckdb/execution/operator/aggregate/physical_perfecthash_aggregate.hpp"
#include "duckdb/execution/operator/aggregate/physical_streaming_window.hpp"
#include "duckdb/execution/operator/aggregate/physical_ungrouped_aggregate.hpp"
#include "duckdb/execution/operator/aggregate/physical_window.hpp"
#include "duckdb/execution/operator/filter/physical_filter.hpp"
#include "duckdb/execution/operator/helper/physical_limit.hpp"
#include "duckdb/execution/operator/helper/physical_secure_view.hpp"
#include "duckdb/execution/operator/helper/physical_streaming_limit.hpp"
#include "duckdb/execution/operator/join/join_filter_pushdown.hpp"
#include "duckdb/execution/operator/join/physical_asof_join.hpp"
#include "duckdb/execution/operator/join/physical_blockwise_nl_join.hpp"
#include "duckdb/execution/operator/join/physical_cross_product.hpp"
#include "duckdb/execution/operator/join/physical_hash_join.hpp"
#include "duckdb/execution/operator/join/physical_iejoin.hpp"
#include "duckdb/execution/operator/join/physical_nested_loop_join.hpp"
#include "duckdb/execution/operator/join/physical_piecewise_merge_join.hpp"
#include "duckdb/execution/operator/order/physical_order.hpp"
#include "duckdb/execution/operator/order/physical_top_n.hpp"
#include "duckdb/execution/operator/persistent/physical_copy_to_file.hpp"
#include "duckdb/execution/operator/projection/physical_projection.hpp"
#include "duckdb/execution/operator/projection/physical_unnest.hpp"
#include "duckdb/execution/operator/scan/physical_column_data_scan.hpp"
#include "duckdb/execution/operator/scan/physical_dummy_scan.hpp"
#include "duckdb/execution/operator/scan/physical_empty_result.hpp"
#include "duckdb/execution/operator/scan/physical_expression_scan.hpp"
#include "duckdb/execution/operator/scan/physical_table_scan.hpp"
#include "duckdb/execution/operator/set/physical_union.hpp"
#include "duckdb/execution/physical_plan_generator.hpp"
#include "duckdb/function/function_serialization.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/main/prepared_statement_data.hpp"
#include "duckdb/main/settings.hpp"
#include "duckdb/optimizer/runtime_filter_cast.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/filter/table_filter_functions.hpp"
#include "duckdb/planner/table_filter_set.hpp"

#include <typeinfo>

namespace duckdb {

namespace {

struct PhysicalPlanWriteState {
	StrictFunctionSerialization functions;
	//! The ids of the filters that scans share with the joins that fill them, by the order of their first use
	unordered_map<const DynamicTableFilterSet *, idx_t> dynamic_filter_ids;
};

struct PhysicalPlanReadState {
	explicit PhysicalPlanReadState(PhysicalPlan &plan) : plan(plan) {
	}

	PhysicalPlan &plan;
	StrictFunctionSerialization functions;
	vector<shared_ptr<DynamicTableFilterSet>> dynamic_filters;
};

//! What all operators have, which is restored before the fields of the operator itself
struct OperatorFields {
	PhysicalOperatorType type;
	vector<LogicalType> types;
	idx_t estimated_cardinality;
	vector<reference<PhysicalOperator>> children;
};

//! A codec belongs to one operator class; a subclass that reuses its operator type needs a codec of its own
template <class T>
const T &CastExact(const PhysicalOperator &op) {
	if (typeid(op) != typeid(T)) {
		throw NotImplementedException("Physical plan codec: operator %s has no codec", op.GetName());
	}
	return op.Cast<T>();
}

//===--------------------------------------------------------------------===//
// Fields that several operators have
//===--------------------------------------------------------------------===//
unique_ptr<Expression> DeserializeExpression(Deserializer &deserializer, field_id_t field_id, const char *tag) {
	auto expression = deserializer.ReadProperty<unique_ptr<Expression>>(field_id, tag);
	if (!expression) {
		throw SerializationException("Physical plan codec: missing expression %s", tag);
	}
	return expression;
}

void CheckExpressions(const vector<unique_ptr<Expression>> &expressions, const char *tag) {
	for (auto &expression : expressions) {
		if (!expression) {
			throw SerializationException("Physical plan codec: missing expression in %s", tag);
		}
	}
}

vector<unique_ptr<Expression>> DeserializeExpressions(Deserializer &deserializer, field_id_t field_id,
                                                      const char *tag) {
	auto expressions = deserializer.ReadProperty<vector<unique_ptr<Expression>>>(field_id, tag);
	CheckExpressions(expressions, tag);
	return expressions;
}

vector<unique_ptr<Expression>> DeserializeExpressions(Deserializer &deserializer, field_id_t field_id, const char *tag,
                                                      ExpressionClass expression_class) {
	auto expressions = DeserializeExpressions(deserializer, field_id, tag);
	for (auto &expression : expressions) {
		if (expression->GetExpressionClass() != expression_class) {
			throw SerializationException("Physical plan codec: unexpected %s in %s",
			                             EnumUtil::ToString(expression->GetExpressionClass()), tag);
		}
	}
	return expressions;
}

//! Statistics are read with the type they describe, which they do not encode themselves
void SerializeStatistics(Serializer &serializer, field_id_t field_id, const char *tag,
                         const unique_ptr<BaseStatistics> &stats) {
	serializer.WriteObject(field_id, tag, [&](Serializer &object) {
		object.WriteProperty(100, "present", stats != nullptr);
		if (stats) {
			object.WriteProperty(101, "type", stats->GetType());
			object.WriteProperty(102, "stats", *stats);
		}
	});
}

unique_ptr<BaseStatistics> DeserializeStatistics(Deserializer &deserializer, field_id_t field_id, const char *tag) {
	unique_ptr<BaseStatistics> result;
	deserializer.ReadObject(field_id, tag, [&](Deserializer &object) {
		if (!object.ReadProperty<bool>(100, "present")) {
			return;
		}
		auto type = object.ReadProperty<LogicalType>(101, "type");
		object.Set<const LogicalType &>(type);
		result = object.ReadProperty<BaseStatistics>(102, "stats").ToUnique();
		object.Unset<LogicalType>();
	});
	return result;
}

void SerializeStatisticsList(Serializer &serializer, field_id_t field_id, const char *tag,
                             const vector<unique_ptr<BaseStatistics>> &stats) {
	serializer.WriteList(field_id, tag, stats.size(), [&](Serializer::List &list, idx_t i) {
		list.WriteObject([&](Serializer &object) { SerializeStatistics(object, 100, "stats", stats[i]); });
	});
}

vector<unique_ptr<BaseStatistics>> DeserializeStatisticsList(Deserializer &deserializer, field_id_t field_id,
                                                             const char *tag) {
	vector<unique_ptr<BaseStatistics>> result;
	deserializer.ReadList(field_id, tag, [&](Deserializer::List &list, idx_t) {
		list.ReadObject([&](Deserializer &object) { result.push_back(DeserializeStatistics(object, 100, "stats")); });
	});
	return result;
}

void SerializeOrders(Serializer &serializer, field_id_t field_id, const char *tag,
                     const vector<BoundOrderByNode> &orders) {
	serializer.WriteList(field_id, tag, orders.size(), [&](Serializer::List &list, idx_t i) {
		auto &order = orders[i];
		list.WriteObject([&](Serializer &object) {
			object.WriteProperty(100, "type", order.type);
			object.WriteProperty(101, "null_order", order.null_order);
			object.WriteProperty(102, "expression", order.expression);
			SerializeStatistics(object, 103, "stats", order.stats);
		});
	});
}

vector<BoundOrderByNode> DeserializeOrders(Deserializer &deserializer, field_id_t field_id, const char *tag) {
	vector<BoundOrderByNode> orders;
	deserializer.ReadList(field_id, tag, [&](Deserializer::List &list, idx_t) {
		list.ReadObject([&](Deserializer &object) {
			auto type = object.ReadProperty<OrderType>(100, "type");
			auto null_order = object.ReadProperty<OrderByNullType>(101, "null_order");
			auto expression = DeserializeExpression(object, 102, "expression");
			auto stats = DeserializeStatistics(object, 103, "stats");
			orders.emplace_back(type, null_order, std::move(expression), std::move(stats));
		});
	});
	return orders;
}

//! The orders of an operator that sorts by them
vector<BoundOrderByNode> DeserializeSortOrders(Deserializer &deserializer, field_id_t field_id, const char *tag) {
	auto orders = DeserializeOrders(deserializer, field_id, tag);
	if (orders.empty()) {
		throw SerializationException("Physical plan codec: %s is empty", tag);
	}
	return orders;
}

void SerializePartitionInfo(Serializer &serializer, const OperatorPartitionInfo &info) {
	serializer.WriteProperty(100, "batch_index", info.batch_index);
	serializer.WriteProperty(101, "preferred_batch_size", info.preferred_batch_size);
	serializer.WriteProperty(102, "partition_columns", info.partition_columns);
}

OperatorPartitionInfo DeserializePartitionInfo(Deserializer &deserializer) {
	OperatorPartitionInfo info;
	info.batch_index = deserializer.ReadProperty<bool>(100, "batch_index");
	info.preferred_batch_size = deserializer.ReadProperty<optional_idx>(101, "preferred_batch_size");
	info.partition_columns = deserializer.ReadProperty<vector<column_t>>(102, "partition_columns");
	return info;
}

//! Dynamic filters are shared by the scan that applies them and the joins that push them. They are empty until the
//! plan runs
void SerializeDynamicFilters(Serializer &serializer, field_id_t field_id, const char *tag,
                             const shared_ptr<DynamicTableFilterSet> &filters, PhysicalPlanWriteState &state) {
	optional_idx id;
	if (filters) {
		id = state.dynamic_filter_ids.emplace(filters.get(), state.dynamic_filter_ids.size()).first->second;
	}
	serializer.WriteProperty(field_id, tag, id);
}

shared_ptr<DynamicTableFilterSet> DeserializeDynamicFilters(Deserializer &deserializer, field_id_t field_id,
                                                            const char *tag, PhysicalPlanReadState &state) {
	auto id = deserializer.ReadProperty<optional_idx>(field_id, tag);
	if (!id.IsValid()) {
		return nullptr;
	}
	auto &filters = state.dynamic_filters;
	if (id.GetIndex() == filters.size()) {
		filters.push_back(make_shared_ptr<DynamicTableFilterSet>());
	}
	if (id.GetIndex() >= filters.size()) {
		throw SerializationException("Physical plan codec: dynamic filters %llu do not exist", id.GetIndex());
	}
	return filters[id.GetIndex()];
}

//===--------------------------------------------------------------------===//
// Scans
//===--------------------------------------------------------------------===//
//! In contrast to TableFilterSet::Serialize, the filters keep their expressions
void SerializeTableFilters(Serializer &serializer, const TableFilterSet &filters) {
	vector<pair<ProjectionIndex, const_reference<TableFilter>>> column_filters;
	for (auto &entry : filters) {
		column_filters.emplace_back(entry.GetIndex(), entry.Filter());
	}
	serializer.WriteList(100, "column_filters", column_filters.size(), [&](Serializer::List &list, idx_t i) {
		list.WriteObject([&](Serializer &object) {
			object.WriteProperty(100, "index", column_filters[i].first);
			object.WriteObject(101, "filter",
			                   [&](Serializer &filter) { column_filters[i].second.get().Serialize(filter); });
		});
	});
	serializer.WriteProperty(101, "multi_column_filters", filters.GetMultiColumnFilters());
}

unique_ptr<TableFilterSet> DeserializeTableFilters(Deserializer &deserializer) {
	auto result = make_uniq<TableFilterSet>();
	deserializer.ReadList(100, "column_filters", [&](Deserializer::List &list, idx_t) {
		list.ReadObject([&](Deserializer &object) {
			auto index = object.ReadProperty<ProjectionIndex>(100, "index");
			unique_ptr<TableFilter> filter;
			object.ReadObject(101, "filter", [&](Deserializer &entry) { filter = TableFilter::Deserialize(entry); });
			if (!index.IsValid() || !filter || filter->filter_type != TableFilterType::EXPRESSION_FILTER) {
				throw SerializationException("Physical plan codec: invalid table filter");
			}
			const auto &expr_filter = filter->Cast<ExpressionFilter>();
			if (!expr_filter.expr || !expr_filter.column_indexes.empty()) {
				throw SerializationException("Physical plan codec: invalid column table filter");
			}
			result->PushFilter(index, std::move(filter));
		});
	});
	for (auto &filter : deserializer.ReadProperty<vector<unique_ptr<TableFilter>>>(101, "multi_column_filters")) {
		if (!filter || filter->filter_type != TableFilterType::EXPRESSION_FILTER) {
			throw SerializationException("Physical plan codec: invalid multi-column table filter");
		}
		const auto &expr_filter = filter->Cast<ExpressionFilter>();
		if (!expr_filter.expr || expr_filter.column_indexes.size() < 2) {
			throw SerializationException("Physical plan codec: invalid multi-column table filter");
		}
		for (const auto &col_index : expr_filter.column_indexes) {
			if (!col_index.IsValid()) {
				throw SerializationException("Physical plan codec: invalid multi-column filter column index");
			}
		}
		result->PushMultiColumnFilter(std::move(filter));
	}
	return result;
}

//! Scans of files write their bind data here. The callbacks of table functions are for logical plans, and a restored
//! logical plan would lack the statistics that binding has read from the files
void SerializeTableFunction(Serializer &serializer, const PhysicalTableScan &scan) {
	const auto reads_files = TableFunctionMultiFileWrapper::CanSerializeBindData(scan.bind_data.get());
	if (!reads_files && !scan.function.HasSerializationCallbacks()) {
		throw NotImplementedException("Physical plan codec: table function %s has no codec", scan.function.GetName());
	}
	serializer.WriteProperty(100, "reads_files", reads_files);
	auto function = scan.function;
	if (reads_files) {
		function.SetSerializeCallback(nullptr);
	}
	serializer.WriteObject(101, "function", [&](Serializer &object) {
		FunctionSerializer::Serialize(object, function, scan.bind_data.get());
	});
	if (reads_files) {
		serializer.WriteObject(102, "bind_data", [&](Serializer &object) {
			TableFunctionMultiFileWrapper::SerializeBindData(object, scan.bind_data->Cast<MultiFileBindData>());
		});
	}
}

//! Restores the function and the bind data of a scan
unique_ptr<FunctionData> DeserializeTableFunction(Deserializer &deserializer, BoundTableFunction &function) {
	unique_ptr<FunctionData> bind_data;
	const auto reads_files = deserializer.ReadProperty<bool>(100, "reads_files");
	deserializer.ReadObject(101, "function", [&](Deserializer &object) {
		auto entry = FunctionSerializer::DeserializeTableFunction(object);
		function = std::move(entry.first);
		if (entry.second) {
			bind_data = FunctionSerializer::FunctionDeserialize(object, function);
		}
	});
	if (reads_files) {
		deserializer.ReadObject(102, "bind_data", [&](Deserializer &object) {
			bind_data = TableFunctionMultiFileWrapper::DeserializeBindData(object, function);
		});
	}
	if (!bind_data) {
		throw SerializationException("Physical plan codec: table function %s without bind data", function.GetName());
	}
	return bind_data;
}

void SerializeTableScan(Serializer &serializer, const PhysicalTableScan &scan, PhysicalPlanWriteState &state) {
	auto table = dynamic_cast<const TableScanBindData *>(scan.bind_data.get());
	if (table && (table->order_options || table->partitions_to_scan)) {
		// the callbacks of the function leave them out
		throw NotImplementedException("Physical plan codec: ordered or partial scan of table %s", table->table.name);
	}
	serializer.WriteObject(200, "function", [&](Serializer &object) { SerializeTableFunction(object, scan); });
	serializer.WriteProperty(201, "returned_types", scan.returned_types);
	serializer.WriteProperty(202, "column_ids", scan.column_ids);
	serializer.WriteProperty(203, "projection_ids", scan.projection_ids);
	serializer.WriteProperty(204, "names", scan.names);
	serializer.WriteProperty(205, "has_table_filters", scan.table_filters != nullptr);
	if (scan.table_filters) {
		serializer.WriteObject(206, "table_filters",
		                       [&](Serializer &object) { SerializeTableFilters(object, *scan.table_filters); });
	}
	serializer.WriteProperty(207, "extra_info", scan.extra_info);
	serializer.WriteProperty(208, "parameters", scan.parameters);
	serializer.WriteProperty(209, "virtual_columns", scan.virtual_columns);
	SerializeDynamicFilters(serializer, 210, "dynamic_filters", scan.dynamic_filters, state);
}

PhysicalOperator &DeserializeTableScan(Deserializer &deserializer, OperatorFields &op, PhysicalPlanReadState &state) {
	BoundTableFunction function;
	unique_ptr<FunctionData> bind_data;
	deserializer.ReadObject(200, "function",
	                        [&](Deserializer &object) { bind_data = DeserializeTableFunction(object, function); });
	auto returned_types = deserializer.ReadProperty<vector<LogicalType>>(201, "returned_types");
	auto column_ids = deserializer.ReadProperty<vector<ColumnIndex>>(202, "column_ids");
	auto projection_ids = deserializer.ReadProperty<vector<idx_t>>(203, "projection_ids");
	auto names = deserializer.ReadProperty<vector<string>>(204, "names");
	unique_ptr<TableFilterSet> table_filters;
	if (deserializer.ReadProperty<bool>(205, "has_table_filters")) {
		deserializer.ReadObject(206, "table_filters",
		                        [&](Deserializer &object) { table_filters = DeserializeTableFilters(object); });
	}
	auto extra_info = deserializer.ReadProperty<ExtraOperatorInfo>(207, "extra_info");
	auto parameters = deserializer.ReadProperty<vector<Value>>(208, "parameters");
	auto virtual_columns = deserializer.ReadProperty<virtual_column_map_t>(209, "virtual_columns");
	auto dynamic_filters = DeserializeDynamicFilters(deserializer, 210, "dynamic_filters", state);
	for (const auto &column_id : column_ids) {
		if (!column_id.IsVirtualColumn() &&
		    (!column_id.HasPrimaryIndex() || column_id.GetPrimaryIndex() >= names.size() ||
		     column_id.GetPrimaryIndex() >= returned_types.size())) {
			throw SerializationException("Physical plan codec: table scan column index is out of range");
		}
	}
	for (const auto proj_id : projection_ids) {
		if (proj_id >= column_ids.size()) {
			throw SerializationException("Physical plan codec: table scan projection index is out of range");
		}
	}
	if (table_filters) {
		for (const auto &entry : *table_filters) {
			if (entry.GetIndex().GetIndex() >= column_ids.size()) {
				throw SerializationException("Physical plan codec: table scan filter index is out of range");
			}
		}
		for (const auto &filter : table_filters->GetMultiColumnFilters()) {
			for (const auto &col_index : filter->Cast<ExpressionFilter>().column_indexes) {
				if (col_index.GetIndex() >= column_ids.size()) {
					throw SerializationException("Physical plan codec: multi-column scan filter index is out of range");
				}
			}
		}
	}
	auto &scan =
	    state.plan
	        .Make<PhysicalTableScan>(std::move(op.types), std::move(function), std::move(bind_data),
	                                 std::move(returned_types), std::move(column_ids), std::move(projection_ids),
	                                 std::move(names), std::move(table_filters), op.estimated_cardinality,
	                                 std::move(extra_info), std::move(parameters), std::move(virtual_columns))
	        .Cast<PhysicalTableScan>();
	scan.dynamic_filters = std::move(dynamic_filters);
	return scan;
}

void SerializeColumnDataScan(Serializer &serializer, const PhysicalColumnDataScan &scan) {
	if (!scan.collection) {
		throw NotImplementedException("Physical plan codec: scan of rows that another operator collects");
	}
	serializer.WriteObject(200, "collection", [&](Serializer &object) { scan.collection->Serialize(object); });
	serializer.WriteProperty(201, "column_ids", scan.column_ids);
	serializer.WriteProperty(202, "source_order", scan.source_order);
}

PhysicalOperator &DeserializeColumnDataScan(Deserializer &deserializer, OperatorFields &op, PhysicalPlan &plan) {
	unique_ptr<ColumnDataCollection> rows;
	deserializer.ReadObject(200, "collection",
	                        [&](Deserializer &object) { rows = ColumnDataCollection::Deserialize(object); });
	auto column_ids = deserializer.ReadProperty<vector<column_t>>(201, "column_ids");
	auto source_order = deserializer.ReadProperty<OrderPreservationType>(202, "source_order");
	if (column_ids.size() != op.types.size()) {
		throw SerializationException("Physical plan codec: scan of %llu columns has %llu types", column_ids.size(),
		                             op.types.size());
	}
	for (idx_t i = 0; i < column_ids.size(); i++) {
		if (column_ids[i] >= rows->ColumnCount() || rows->Types()[column_ids[i]] != op.types[i]) {
			throw SerializationException("Physical plan codec: scanned column %llu does not match the rows", i);
		}
	}
	auto &scan = plan.Make<PhysicalColumnDataScan>(std::move(op.types), op.type, op.estimated_cardinality,
	                                               std::move(rows), std::move(column_ids))
	                 .Cast<PhysicalColumnDataScan>();
	scan.source_order = source_order;
	return scan;
}

PhysicalOperator &DeserializeExpressionScan(Deserializer &deserializer, OperatorFields &op, PhysicalPlan &plan) {
	auto rows = deserializer.ReadProperty<vector<vector<unique_ptr<Expression>>>>(200, "expressions");
	for (auto &row : rows) {
		CheckExpressions(row, "expressions");
		if (row.size() != op.types.size()) {
			throw SerializationException("Physical plan codec: row of %llu expressions for %llu columns", row.size(),
			                             op.types.size());
		}
	}
	return plan.Make<PhysicalExpressionScan>(std::move(op.types), std::move(rows), op.estimated_cardinality);
}

//===--------------------------------------------------------------------===//
// Joins
//===--------------------------------------------------------------------===//
void SerializeJoinCondition(Serializer &serializer, const JoinCondition &condition) {
	if (!condition.IsComparison()) {
		throw NotImplementedException("Physical plan codec: join condition is not a comparison");
	}
	serializer.WriteProperty(100, "left", condition.LeftReference());
	serializer.WriteProperty(101, "right", condition.RightReference());
	serializer.WriteProperty(102, "comparison", condition.GetComparisonType());
	// the join decides by the statistics whether it uses a perfect hash table
	SerializeStatistics(serializer, 103, "left_stats", condition.GetLeftStats());
	SerializeStatistics(serializer, 104, "right_stats", condition.GetRightStats());
}

JoinCondition DeserializeJoinCondition(Deserializer &deserializer) {
	auto left = DeserializeExpression(deserializer, 100, "left");
	auto right = DeserializeExpression(deserializer, 101, "right");
	auto comparison = deserializer.ReadProperty<ExpressionType>(102, "comparison");
	JoinCondition condition(std::move(left), std::move(right), comparison);
	condition.SetLeftStats(DeserializeStatistics(deserializer, 103, "left_stats"));
	condition.SetRightStats(DeserializeStatistics(deserializer, 104, "right_stats"));
	return condition;
}

void SerializePushdownColumn(Serializer &serializer, const JoinFilterPushdownColumn &column) {
	serializer.WriteProperty(100, "join_filter_idx", column.join_filter_idx);
	serializer.WriteProperty(101, "probe_column_index", column.probe_column_index);
	serializer.WriteProperty(102, "storage_type", column.storage_type);
	serializer.WriteProperty(103, "mode", column.mode);
	auto &casts = column.runtime_filter_casts;
	serializer.WriteList(104, "runtime_filter_casts", casts.size(), [&](Serializer::List &list, idx_t i) {
		list.WriteObject([&](Serializer &object) {
			object.WriteProperty(100, "target_type", casts[i].target_type);
			object.WriteProperty(101, "is_try_cast", casts[i].mode == RuntimeFilterCastMode::TRY_CAST);
		});
	});
}

JoinFilterPushdownColumn DeserializePushdownColumn(Deserializer &deserializer) {
	JoinFilterPushdownColumn column;
	column.join_filter_idx = deserializer.ReadProperty<idx_t>(100, "join_filter_idx");
	column.probe_column_index = deserializer.ReadProperty<ColumnBinding>(101, "probe_column_index");
	column.storage_type = deserializer.ReadProperty<LogicalType>(102, "storage_type");
	column.mode = deserializer.ReadProperty<JoinFilterPushdownMode>(103, "mode");
	deserializer.ReadList(104, "runtime_filter_casts", [&](Deserializer::List &list, idx_t) {
		list.ReadObject([&](Deserializer &object) {
			auto target_type = object.ReadProperty<LogicalType>(100, "target_type");
			auto is_try_cast = object.ReadProperty<bool>(101, "is_try_cast");
			column.runtime_filter_casts.emplace_back(std::move(target_type), is_try_cast
			                                                                     ? RuntimeFilterCastMode::TRY_CAST
			                                                                     : RuntimeFilterCastMode::DEFAULT_CAST);
		});
	});
	return column;
}

void SerializeFilterPushdown(Serializer &serializer, const JoinFilterPushdownInfo &info,
                             PhysicalPlanWriteState &state) {
	serializer.WriteProperty(100, "join_condition", info.join_condition);
	// The scans below the join are written before it. A join in a part of a plan can have targets outside of this part,
	// for which it would compute filters that nothing reads.
	vector<const_reference<JoinFilterPushdownFilter>> targets;
	for (auto &target : info.probe_info) {
		if (state.dynamic_filter_ids.count(target.dynamic_filters.get()) > 0) {
			targets.push_back(target);
		}
	}
	serializer.WriteList(101, "probe_info", targets.size(), [&](Serializer::List &list, idx_t i) {
		auto &target = targets[i].get();
		list.WriteObject([&](Serializer &object) {
			SerializeDynamicFilters(object, 100, "dynamic_filters", target.dynamic_filters, state);
			object.WriteList(101, "columns", target.columns.size(), [&](Serializer::List &columns, idx_t c) {
				columns.WriteObject([&](Serializer &column) { SerializePushdownColumn(column, target.columns[c]); });
			});
			object.WriteProperty(102, "estimated_scan_cardinality", target.estimated_scan_cardinality);
		});
	});
	serializer.WriteProperty(102, "min_max_aggregates", info.min_max_aggregates);
	serializer.WriteProperty(103, "build_side_has_filter", info.build_side_has_filter);
}

unique_ptr<JoinFilterPushdownInfo> DeserializeFilterPushdown(Deserializer &deserializer, PhysicalPlanReadState &state) {
	auto info = make_uniq<JoinFilterPushdownInfo>();
	info->join_condition = deserializer.ReadProperty<vector<idx_t>>(100, "join_condition");
	deserializer.ReadList(101, "probe_info", [&](Deserializer::List &list, idx_t) {
		list.ReadObject([&](Deserializer &object) {
			JoinFilterPushdownFilter target;
			target.dynamic_filters = DeserializeDynamicFilters(object, 100, "dynamic_filters", state);
			if (!target.dynamic_filters) {
				throw SerializationException("Physical plan codec: join filter pushdown without a target");
			}
			object.ReadList(101, "columns", [&](Deserializer::List &columns, idx_t) {
				columns.ReadObject(
				    [&](Deserializer &column) { target.columns.push_back(DeserializePushdownColumn(column)); });
			});
			target.estimated_scan_cardinality = object.ReadProperty<idx_t>(102, "estimated_scan_cardinality");
			info->probe_info.push_back(std::move(target));
		});
	});
	info->min_max_aggregates =
	    DeserializeExpressions(deserializer, 102, "min_max_aggregates", ExpressionClass::BOUND_AGGREGATE);
	info->build_side_has_filter = deserializer.ReadProperty<bool>(103, "build_side_has_filter");
	return info;
}

//! The fields that comparison joins have in common
void SerializeComparisonJoin(Serializer &serializer, const PhysicalComparisonJoin &join,
                             PhysicalPlanWriteState &state) {
	serializer.WriteProperty(200, "join_type", join.join_type);
	serializer.WriteList(201, "conditions", join.conditions.size(), [&](Serializer::List &list, idx_t i) {
		list.WriteObject([&](Serializer &object) { SerializeJoinCondition(object, join.conditions[i]); });
	});
	serializer.WriteProperty(202, "predicate", join.predicate);
	serializer.WriteProperty(203, "has_filter_pushdown", join.filter_pushdown != nullptr);
	if (join.filter_pushdown) {
		serializer.WriteObject(204, "filter_pushdown", [&](Serializer &object) {
			SerializeFilterPushdown(object, *join.filter_pushdown, state);
		});
	}
}

template <class T>
T &DeserializeComparisonJoin(Deserializer &deserializer, OperatorFields &op, PhysicalPlanReadState &state) {
	auto join_type = deserializer.ReadProperty<JoinType>(200, "join_type");
	auto &join = state.plan.Make<T>(std::move(op.types), join_type, op.estimated_cardinality).template Cast<T>();
	deserializer.ReadList(201, "conditions", [&](Deserializer::List &list, idx_t) {
		list.ReadObject([&](Deserializer &object) { join.conditions.push_back(DeserializeJoinCondition(object)); });
	});
	join.predicate = deserializer.ReadProperty<unique_ptr<Expression>>(202, "predicate");
	if (deserializer.ReadProperty<bool>(203, "has_filter_pushdown")) {
		deserializer.ReadObject(204, "filter_pushdown", [&](Deserializer &object) {
			join.filter_pushdown = DeserializeFilterPushdown(object, state);
		});
	}
	if (join.conditions.empty()) {
		throw SerializationException("Physical plan codec: %s without conditions", join.GetName());
	}
	return join;
}

void SerializeProjectionColumns(Serializer &serializer, field_id_t field_id, const char *tag,
                                const PhysicalHashJoin::JoinProjectionColumns &columns) {
	serializer.WriteObject(field_id, tag, [&](Serializer &object) {
		object.WriteProperty(100, "col_idxs", columns.col_idxs);
		object.WriteProperty(101, "col_types", columns.col_types);
	});
}

PhysicalHashJoin::JoinProjectionColumns DeserializeProjectionColumns(Deserializer &deserializer, field_id_t field_id,
                                                                     const char *tag) {
	PhysicalHashJoin::JoinProjectionColumns result;
	deserializer.ReadObject(field_id, tag, [&](Deserializer &object) {
		result.col_idxs = object.ReadProperty<vector<idx_t>>(100, "col_idxs");
		result.col_types = object.ReadProperty<vector<LogicalType>>(101, "col_types");
	});
	return result;
}

void SerializeHashJoin(Serializer &serializer, const PhysicalHashJoin &join, PhysicalPlanWriteState &state) {
	SerializeComparisonJoin(serializer, join, state);
	serializer.WriteProperty(205, "condition_types", join.condition_types);
	SerializeProjectionColumns(serializer, 206, "payload_columns", join.payload_columns);
	SerializeProjectionColumns(serializer, 207, "lhs_output_columns", join.lhs_output_columns);
	SerializeProjectionColumns(serializer, 208, "rhs_output_columns", join.rhs_output_columns);
	SerializeProjectionColumns(serializer, 209, "lhs_probe_columns", join.lhs_probe_columns);
	serializer.WriteProperty(210, "lhs_output_in_probe", join.lhs_output_in_probe);
	serializer.WriteProperty(211, "delim_types", join.delim_types);
	serializer.WriteProperty(212, "has_residual_info", join.residual_info != nullptr);
	if (join.residual_info) {
		auto &info = *join.residual_info;
		serializer.WriteObject(213, "residual_info", [&](Serializer &object) {
			object.WriteProperty(100, "build_input_to_layout_map", info.build_input_to_layout_map);
			object.WriteProperty(101, "probe_input_to_probe_map", info.probe_input_to_probe_map);
			object.WriteProperty(102, "probe_types", info.probe_types);
		});
	}
}

PhysicalOperator &DeserializeHashJoin(Deserializer &deserializer, OperatorFields &op, PhysicalPlanReadState &state) {
	auto &join = DeserializeComparisonJoin<PhysicalHashJoin>(deserializer, op, state);
	join.condition_types = deserializer.ReadProperty<vector<LogicalType>>(205, "condition_types");
	join.payload_columns = DeserializeProjectionColumns(deserializer, 206, "payload_columns");
	join.lhs_output_columns = DeserializeProjectionColumns(deserializer, 207, "lhs_output_columns");
	join.rhs_output_columns = DeserializeProjectionColumns(deserializer, 208, "rhs_output_columns");
	join.lhs_probe_columns = DeserializeProjectionColumns(deserializer, 209, "lhs_probe_columns");
	join.lhs_output_in_probe = deserializer.ReadProperty<vector<idx_t>>(210, "lhs_output_in_probe");
	join.delim_types = deserializer.ReadProperty<vector<LogicalType>>(211, "delim_types");
	if (deserializer.ReadProperty<bool>(212, "has_residual_info")) {
		auto info = make_uniq<ResidualPredicateInfo>();
		deserializer.ReadObject(213, "residual_info", [&](Deserializer &object) {
			info->build_input_to_layout_map =
			    object.ReadProperty<unordered_map<idx_t, idx_t>>(100, "build_input_to_layout_map");
			info->probe_input_to_probe_map =
			    object.ReadProperty<unordered_map<idx_t, idx_t>>(101, "probe_input_to_probe_map");
			info->probe_types = object.ReadProperty<vector<LogicalType>>(102, "probe_types");
		});
		join.residual_info = std::move(info);
	}
	return join;
}

//! The joins that sort both of their sides
template <class T>
void SerializeRangeJoin(Serializer &serializer, const T &join, PhysicalPlanWriteState &state) {
	SerializeComparisonJoin(serializer, join, state);
	serializer.WriteProperty(205, "left_projection_map", join.left_projection_map);
	serializer.WriteProperty(206, "right_projection_map", join.right_projection_map);
	serializer.WriteProperty(207, "unprojected_types", join.unprojected_types);
	serializer.WriteProperty(208, "join_key_types", join.join_key_types);
	SerializeOrders(serializer, 209, "lhs_orders", join.lhs_orders);
	SerializeOrders(serializer, 210, "rhs_orders", join.rhs_orders);
}

template <class T>
PhysicalOperator &DeserializeRangeJoin(Deserializer &deserializer, OperatorFields &op, PhysicalPlanReadState &state) {
	auto &join = DeserializeComparisonJoin<T>(deserializer, op, state);
	join.left_projection_map = deserializer.ReadProperty<vector<idx_t>>(205, "left_projection_map");
	join.right_projection_map = deserializer.ReadProperty<vector<idx_t>>(206, "right_projection_map");
	join.unprojected_types = deserializer.ReadProperty<vector<LogicalType>>(207, "unprojected_types");
	join.join_key_types = deserializer.ReadProperty<vector<LogicalType>>(208, "join_key_types");
	join.lhs_orders = DeserializeSortOrders(deserializer, 209, "lhs_orders");
	join.rhs_orders = DeserializeSortOrders(deserializer, 210, "rhs_orders");
	return join;
}

void SerializeAsOfJoin(Serializer &serializer, const PhysicalAsOfJoin &join, PhysicalPlanWriteState &state) {
	SerializeComparisonJoin(serializer, join, state);
	serializer.WriteProperty(205, "join_key_types", join.join_key_types);
	serializer.WriteProperty(206, "null_sensitive", join.null_sensitive);
	serializer.WriteProperty(207, "comparison_type", join.comparison_type);
	serializer.WriteProperty(208, "lhs_partitions", join.lhs_partitions);
	serializer.WriteProperty(209, "rhs_partitions", join.rhs_partitions);
	SerializeOrders(serializer, 210, "lhs_orders", join.lhs_orders);
	SerializeOrders(serializer, 211, "rhs_orders", join.rhs_orders);
	serializer.WriteProperty(212, "right_projection_map", join.right_projection_map);
	auto &infos = join.partition_infos;
	serializer.WriteList(213, "partition_infos", infos.size(), [&](Serializer::List &list, idx_t i) {
		list.WriteObject([&](Serializer &object) { SerializePartitionInfo(object, infos[i]); });
	});
}

PhysicalOperator &DeserializeAsOfJoin(Deserializer &deserializer, OperatorFields &op, PhysicalPlanReadState &state) {
	auto &join = DeserializeComparisonJoin<PhysicalAsOfJoin>(deserializer, op, state);
	join.join_key_types = deserializer.ReadProperty<vector<LogicalType>>(205, "join_key_types");
	join.null_sensitive = deserializer.ReadProperty<vector<column_t>>(206, "null_sensitive");
	join.comparison_type = deserializer.ReadProperty<ExpressionType>(207, "comparison_type");
	join.lhs_partitions = DeserializeExpressions(deserializer, 208, "lhs_partitions");
	join.rhs_partitions = DeserializeExpressions(deserializer, 209, "rhs_partitions");
	join.lhs_orders = DeserializeSortOrders(deserializer, 210, "lhs_orders");
	join.rhs_orders = DeserializeSortOrders(deserializer, 211, "rhs_orders");
	join.right_projection_map = deserializer.ReadProperty<vector<idx_t>>(212, "right_projection_map");
	deserializer.ReadList(213, "partition_infos", [&](Deserializer::List &list, idx_t) {
		list.ReadObject(
		    [&](Deserializer &object) { join.partition_infos.push_back(DeserializePartitionInfo(object)); });
	});
	return join;
}

//===--------------------------------------------------------------------===//
// Aggregates and windows
//===--------------------------------------------------------------------===//
//! The constructors of grouped aggregates replace the column of each filter by its position in the payload. The column
//! is encoded separately, so that the constructor finds it when the operator is restored
vector<optional_idx> GetFilterColumns(const vector<unique_ptr<Expression>> &aggregates,
                                      const reference_map_t<const Expression, size_t> &filter_indexes) {
	vector<optional_idx> result;
	for (auto &aggregate : aggregates) {
		auto &filter = aggregate->Cast<BoundAggregateExpression>().GetFilter();
		result.push_back(filter ? optional_idx(filter_indexes.at(*filter)) : optional_idx());
	}
	return result;
}

vector<unique_ptr<Expression>> DeserializeGroupedAggregates(Deserializer &deserializer, idx_t child_columns) {
	auto aggregates = DeserializeExpressions(deserializer, 200, "aggregates", ExpressionClass::BOUND_AGGREGATE);
	auto filter_columns = deserializer.ReadProperty<vector<optional_idx>>(201, "filter_columns");
	if (filter_columns.size() != aggregates.size()) {
		throw SerializationException("Physical plan codec: %llu filter columns for %llu aggregates",
		                             filter_columns.size(), aggregates.size());
	}
	for (idx_t i = 0; i < aggregates.size(); i++) {
		auto &aggregate = aggregates[i]->Cast<BoundAggregateExpression>();
		if (!aggregate.Function().HasStateCombineCallback()) {
			throw SerializationException("Physical plan codec: %s cannot be a grouped aggregate",
			                             aggregate.Function().GetName());
		}
		for (const auto &child : aggregate.GetChildren()) {
			if (!child || child->GetExpressionClass() != ExpressionClass::BOUND_REF ||
			    child->Cast<BoundReferenceExpression>().Index() >= child_columns) {
				throw SerializationException("Physical plan codec: grouped aggregate argument is not a valid column");
			}
		}
		auto &filter = aggregate.GetFilterMutable();
		if (!filter) {
			continue;
		}
		if (filter->GetExpressionClass() != ExpressionClass::BOUND_REF || !filter_columns[i].IsValid() ||
		    filter_columns[i].GetIndex() >= child_columns) {
			throw SerializationException("Physical plan codec: aggregate filter is not a valid column");
		}
		filter->Cast<BoundReferenceExpression>().IndexMutable() = filter_columns[i].GetIndex();
	}
	return aggregates;
}

void CheckGroupColumnReferences(const vector<unique_ptr<Expression>> &groups, idx_t child_columns) {
	for (const auto &group : groups) {
		if (group->Cast<BoundReferenceExpression>().Index() >= child_columns) {
			throw SerializationException("Physical plan codec: group column index is out of range");
		}
	}
}

template <class SET>
void CheckGroupIndexes(const SET &indexes, idx_t group_count) {
	for (auto &index : indexes) {
		if (!index.IsValid() || index.GetIndex() >= group_count) {
			throw SerializationException("Physical plan codec: group %llu does not exist", index.GetIndexUnsafe());
		}
	}
}

void SerializeHashAggregate(Serializer &serializer, const PhysicalHashAggregate &aggregate) {
	auto &data = aggregate.grouped_aggregate_data;
	serializer.WriteProperty(200, "aggregates", data.aggregates);
	serializer.WriteProperty(201, "filter_columns", GetFilterColumns(data.aggregates, aggregate.filter_indexes));
	serializer.WriteProperty(202, "groups", data.groups);
	serializer.WriteProperty(203, "grouping_sets", aggregate.grouping_sets);
	serializer.WriteProperty(204, "grouping_functions", data.grouping_functions);
	serializer.WriteProperty(205, "group_validity", aggregate.group_validity);
	serializer.WriteProperty(206, "distinct_validity", aggregate.distinct_validity);
}

PhysicalOperator &DeserializeHashAggregate(Deserializer &deserializer, OperatorFields &op, PhysicalPlan &plan) {
	const idx_t child_columns = op.children[0].get().types.size();
	auto aggregates = DeserializeGroupedAggregates(deserializer, child_columns);
	auto groups = DeserializeExpressions(deserializer, 202, "groups", ExpressionClass::BOUND_REF);
	CheckGroupColumnReferences(groups, child_columns);
	auto grouping_sets = deserializer.ReadProperty<vector<GroupingSet>>(203, "grouping_sets");
	auto grouping_functions =
	    deserializer.ReadProperty<vector<unsafe_vector<ProjectionIndex>>>(204, "grouping_functions");
	auto group_validity = deserializer.ReadProperty<TupleDataValidityType>(205, "group_validity");
	auto distinct_validity = deserializer.ReadProperty<TupleDataValidityType>(206, "distinct_validity");
	for (auto &grouping_set : grouping_sets) {
		CheckGroupIndexes(grouping_set, groups.size());
	}
	for (auto &grouping_function : grouping_functions) {
		if (grouping_function.size() >= sizeof(int64_t) * 8) {
			throw SerializationException("Physical plan codec: grouping function has too many columns");
		}
		CheckGroupIndexes(grouping_function, groups.size());
	}
	return plan.Make<PhysicalHashAggregate>(deserializer.Get<ClientContext &>(), std::move(op.types),
	                                        std::move(aggregates), std::move(groups), std::move(grouping_sets),
	                                        std::move(grouping_functions), op.estimated_cardinality, group_validity,
	                                        distinct_validity);
}

void SerializePerfectHashAggregate(Serializer &serializer, const PhysicalPerfectHashAggregate &aggregate) {
	serializer.WriteProperty(200, "aggregates", aggregate.aggregates);
	serializer.WriteProperty(201, "filter_columns", GetFilterColumns(aggregate.aggregates, aggregate.filter_indexes));
	serializer.WriteProperty(202, "groups", aggregate.groups);
	serializer.WriteProperty(203, "group_minima", aggregate.group_minima);
	serializer.WriteProperty(204, "required_bits", aggregate.required_bits);
}

PhysicalOperator &DeserializePerfectHashAggregate(Deserializer &deserializer, OperatorFields &op, PhysicalPlan &plan) {
	const idx_t child_columns = op.children[0].get().types.size();
	auto aggregates = DeserializeGroupedAggregates(deserializer, child_columns);
	for (const auto &aggregate : aggregates) {
		if (aggregate->Cast<BoundAggregateExpression>().IsDistinct()) {
			throw SerializationException("Physical plan codec: perfect hash aggregate cannot be distinct");
		}
	}
	auto groups = DeserializeExpressions(deserializer, 202, "groups", ExpressionClass::BOUND_REF);
	CheckGroupColumnReferences(groups, child_columns);
	auto group_minima = deserializer.ReadProperty<vector<Value>>(203, "group_minima");
	auto required_bits = deserializer.ReadProperty<vector<idx_t>>(204, "required_bits");
	if (groups.empty() || group_minima.size() != groups.size() || required_bits.size() != groups.size()) {
		throw SerializationException("Physical plan codec: %llu groups with %llu minima and %llu bit widths",
		                             groups.size(), group_minima.size(), required_bits.size());
	}
	auto &context = deserializer.Get<ClientContext &>();
	const auto max_bits = MinValue<idx_t>(MaxValue<idx_t>(Settings::Get<PerfectHtThresholdSetting>(context), 20), 32);
	idx_t total_bits = 0;
	// the operator takes the minima from statistics
	vector<unique_ptr<BaseStatistics>> group_stats;
	for (idx_t i = 0; i < groups.size(); i++) {
		if (required_bits[i] == 0 || required_bits[i] > max_bits - total_bits) {
			throw SerializationException("Physical plan codec: perfect hash aggregate bit width is out of range");
		}
		total_bits += required_bits[i];
		auto &type = groups[i]->GetReturnType();
		if (!TypeIsIntegral(type.InternalType()) || group_minima[i].IsNull() || group_minima[i].type() != type) {
			throw SerializationException("Physical plan codec: group %llu has no minimum", i);
		}
		auto stats = NumericStats::CreateUnknown(type);
		NumericStats::SetMin(stats, group_minima[i]);
		group_stats.push_back(stats.ToUnique());
	}
	return plan.Make<PhysicalPerfectHashAggregate>(context, std::move(op.types), std::move(aggregates),
	                                               std::move(groups), group_stats, std::move(required_bits),
	                                               op.estimated_cardinality);
}

void SerializeWindow(Serializer &serializer, const PhysicalWindow &window) {
	serializer.WriteProperty(200, "select_list", window.select_list);
	serializer.WriteObject(201, "partition_info",
	                       [&](Serializer &object) { SerializePartitionInfo(object, window.partition_info); });
	serializer.WriteList(202, "partitions_stats", window.select_list.size(), [&](Serializer::List &list, idx_t i) {
		list.WriteObject([&](Serializer &object) {
			SerializeStatisticsList(object, 100, "stats",
			                        window.select_list[i]->Cast<BoundWindowExpression>().PartitionsStats());
		});
	});
	serializer.WriteList(203, "expr_stats", window.select_list.size(), [&](Serializer::List &list, idx_t i) {
		list.WriteObject([&](Serializer &object) {
			SerializeStatisticsList(object, 100, "stats",
			                        window.select_list[i]->Cast<BoundWindowExpression>().ExprStats());
		});
	});
}

PhysicalOperator &DeserializeWindow(Deserializer &deserializer, OperatorFields &op, PhysicalPlan &plan) {
	auto select_list = DeserializeExpressions(deserializer, 200, "select_list", ExpressionClass::BOUND_WINDOW);
	if (select_list.empty()) {
		throw SerializationException("Physical plan codec: window has no expressions");
	}
	OperatorPartitionInfo partition_info;
	deserializer.ReadObject(201, "partition_info",
	                        [&](Deserializer &object) { partition_info = DeserializePartitionInfo(object); });
	deserializer.ReadList(202, "partitions_stats", [&](Deserializer::List &list, idx_t i) {
		if (i >= select_list.size()) {
			throw SerializationException("Physical plan codec: window %llu does not exist", i);
		}
		auto &window = select_list[i]->Cast<BoundWindowExpression>();
		list.ReadObject([&](Deserializer &object) {
			window.PartitionsStatsMutable() = DeserializeStatisticsList(object, 100, "stats");
		});
		// there are more if the optimizer has propagated the statistics several times, of which the first ones count
		if (!window.PartitionsStats().empty() && window.PartitionsStats().size() < window.Partitions().size()) {
			throw SerializationException("Physical plan codec: statistics of %llu of %llu partition keys",
			                             window.PartitionsStats().size(), window.Partitions().size());
		}
	});
	deserializer.ReadList(203, "expr_stats", [&](Deserializer::List &list, idx_t i) {
		if (i >= select_list.size()) {
			throw SerializationException("Physical plan codec: window %llu does not exist", i);
		}
		auto &window = select_list[i]->Cast<BoundWindowExpression>();
		list.ReadObject(
		    [&](Deserializer &object) { window.ExprStatsMutable() = DeserializeStatisticsList(object, 100, "stats"); });
		// Frame endpoint statistics always come in (start, end) pairs when propagated.
		if (!window.ExprStats().empty() && window.ExprStats().size() < 2) {
			throw SerializationException("Physical plan codec: window %llu has %llu frame statistics", i,
			                             window.ExprStats().size());
		}
		if (!window.ExprStats().empty()) {
			const optional_ptr<const Expression> endpoints[2] = {window.StartExpr().get(), window.EndExpr().get()};
			for (idx_t idx = 0; idx < 2; idx++) {
				auto &stat = window.ExprStats()[idx];
				if (stat && (!endpoints[idx] ||
				             stat->GetType().InternalType() != endpoints[idx]->GetReturnType().InternalType())) {
					throw SerializationException("Physical plan codec: window %llu frame statistic %llu does not match",
					                             i, idx);
				}
			}
		}
	});
	auto &window = plan.Make<PhysicalWindow>(std::move(op.types), std::move(select_list), op.estimated_cardinality,
	                                         partition_info.partition_columns)
	                   .Cast<PhysicalWindow>();
	window.partition_info = std::move(partition_info);
	return window;
}

//===--------------------------------------------------------------------===//
// Orders, limits and COPY to files
//===--------------------------------------------------------------------===//
void SerializeTopN(Serializer &serializer, const PhysicalTopN &top_n, PhysicalPlanWriteState &state) {
	SerializeOrders(serializer, 200, "orders", top_n.orders);
	serializer.WriteProperty(201, "limit", top_n.limit);
	serializer.WriteProperty(202, "offset", top_n.offset);
	serializer.WriteObject(203, "dynamic_filter", [&](Serializer &object) {
		DynamicFilterData::SerializeShared(object, state.functions, top_n.dynamic_filter);
	});
}

PhysicalOperator &DeserializeTopN(Deserializer &deserializer, OperatorFields &op, PhysicalPlanReadState &state) {
	auto orders = DeserializeSortOrders(deserializer, 200, "orders");
	auto limit = deserializer.ReadProperty<idx_t>(201, "limit");
	auto offset = deserializer.ReadProperty<idx_t>(202, "offset");
	shared_ptr<DynamicFilterData> dynamic_filter;
	deserializer.ReadObject(203, "dynamic_filter", [&](Deserializer &object) {
		dynamic_filter = DynamicFilterData::DeserializeShared(object, state.functions);
	});
	return state.plan.Make<PhysicalTopN>(std::move(op.types), std::move(orders), limit, offset,
	                                     std::move(dynamic_filter), op.estimated_cardinality);
}

PhysicalOperator &DeserializeOrder(Deserializer &deserializer, OperatorFields &op, PhysicalPlan &plan) {
	auto orders = DeserializeSortOrders(deserializer, 200, "orders");
	auto projections = deserializer.ReadProperty<vector<idx_t>>(201, "projections");
	auto is_index_sort = deserializer.ReadProperty<bool>(202, "is_index_sort");
	return plan.Make<PhysicalOrder>(std::move(op.types), std::move(orders), std::move(projections),
	                                op.estimated_cardinality, is_index_sort);
}

void SerializeCopyToFile(Serializer &serializer, const PhysicalCopyToFile &copy) {
	auto &function = copy.function;
	if (!function.serialize || !function.deserialize) {
		throw NotImplementedException("Physical plan codec: copy function %s has no codec", function.name);
	}
	serializer.WriteProperty(200, "function", function.name);
	serializer.WriteObject(201, "bind_data",
	                       [&](Serializer &object) { function.serialize(object, *copy.bind_data, function); });
	serializer.WriteProperty(202, "names", copy.names);
	serializer.WriteProperty(203, "expected_types", copy.expected_types);
	serializer.WriteProperty(204, "file_path", copy.file_path);
	serializer.WriteProperty(205, "filename_pattern", copy.filename_pattern);
	serializer.WriteProperty(206, "file_extension", copy.file_extension);
	serializer.WriteProperty(207, "parallel", copy.parallel);
	serializer.WriteProperty(208, "per_thread_output", copy.per_thread_output);
	serializer.WriteProperty(209, "batch_size", copy.batch_size);
	serializer.WriteProperty(210, "batch_size_bytes", copy.batch_size_bytes);
	serializer.WriteProperty(211, "batches_per_file", copy.batches_per_file);
	serializer.WriteProperty(212, "file_size_bytes", copy.file_size_bytes);
	serializer.WriteProperty(213, "use_tmp_file", copy.use_tmp_file);
	serializer.WriteProperty(214, "overwrite_mode", copy.overwrite_mode);
	serializer.WriteProperty(215, "return_type", copy.return_type);
	serializer.WriteProperty(216, "query_names", copy.query_names);
	serializer.WriteProperty(217, "query_types", copy.query_types);
	serializer.WriteProperty(218, "write_empty_file", copy.write_empty_file);
	serializer.WriteProperty(219, "partition_columns", copy.partition_columns);
	serializer.WriteProperty(220, "partition_output", copy.partition_output);
	serializer.WriteProperty(221, "write_partition_columns", copy.write_partition_columns);
	serializer.WriteProperty(222, "hive_file_pattern", copy.hive_file_pattern);
	serializer.WriteProperty(223, "partition_path_expression", copy.partition_path_expression);
	SerializeStatisticsList(serializer, 224, "partition_stats", copy.partition_stats);
	SerializeOrders(serializer, 225, "order_columns", copy.order_columns);
}

PhysicalOperator &DeserializeCopyToFile(Deserializer &deserializer, OperatorFields &op, PhysicalPlan &plan) {
	auto name = deserializer.ReadProperty<string>(200, "function");
	auto function = Catalog::GetEntry<CopyFunctionCatalogEntry>(
	                    deserializer.Get<ClientContext &>(),
	                    QualifiedName(Identifier::SystemCatalog(), Identifier::DefaultSchema(), Identifier(name)))
	                    .function;
	if (!function.deserialize) {
		throw SerializationException("Physical plan codec: copy function %s has no codec", name);
	}
	unique_ptr<FunctionData> bind_data;
	deserializer.ReadObject(201, "bind_data",
	                        [&](Deserializer &object) { bind_data = function.deserialize(object, function); });
	auto &copy = plan.Make<PhysicalCopyToFile>(std::move(op.types), std::move(function), std::move(bind_data),
	                                           op.estimated_cardinality)
	                 .Cast<PhysicalCopyToFile>();
	copy.names = deserializer.ReadProperty<vector<Identifier>>(202, "names");
	copy.expected_types = deserializer.ReadProperty<vector<LogicalType>>(203, "expected_types");
	copy.file_path = deserializer.ReadProperty<string>(204, "file_path");
	copy.filename_pattern = deserializer.ReadProperty<FilenamePattern>(205, "filename_pattern");
	copy.file_extension = deserializer.ReadProperty<string>(206, "file_extension");
	copy.parallel = deserializer.ReadProperty<bool>(207, "parallel");
	copy.per_thread_output = deserializer.ReadProperty<bool>(208, "per_thread_output");
	copy.batch_size = deserializer.ReadProperty<optional_idx>(209, "batch_size");
	copy.batch_size_bytes = deserializer.ReadProperty<optional_idx>(210, "batch_size_bytes");
	copy.batches_per_file = deserializer.ReadProperty<optional_idx>(211, "batches_per_file");
	copy.file_size_bytes = deserializer.ReadProperty<optional_idx>(212, "file_size_bytes");
	copy.use_tmp_file = deserializer.ReadProperty<bool>(213, "use_tmp_file");
	copy.overwrite_mode = deserializer.ReadProperty<CopyOverwriteMode>(214, "overwrite_mode");
	copy.return_type = deserializer.ReadProperty<CopyFunctionReturnType>(215, "return_type");
	copy.query_names = deserializer.ReadProperty<vector<Identifier>>(216, "query_names");
	copy.query_types = deserializer.ReadProperty<vector<LogicalType>>(217, "query_types");
	copy.write_empty_file = deserializer.ReadProperty<bool>(218, "write_empty_file");
	copy.partition_columns = deserializer.ReadProperty<vector<idx_t>>(219, "partition_columns");
	copy.partition_output = deserializer.ReadProperty<bool>(220, "partition_output");
	copy.write_partition_columns = deserializer.ReadProperty<bool>(221, "write_partition_columns");
	copy.hive_file_pattern = deserializer.ReadProperty<bool>(222, "hive_file_pattern");
	copy.partition_path_expression =
	    deserializer.ReadProperty<unique_ptr<Expression>>(223, "partition_path_expression");
	copy.partition_stats = DeserializeStatisticsList(deserializer, 224, "partition_stats");
	copy.order_columns = DeserializeOrders(deserializer, 225, "order_columns");
	return copy;
}

//===--------------------------------------------------------------------===//
// Operators
//===--------------------------------------------------------------------===//
//! Writes the fields of the operator itself
void SerializeOperator(Serializer &serializer, const PhysicalOperator &op, PhysicalPlanWriteState &state) {
	switch (op.type) {
	case PhysicalOperatorType::TABLE_SCAN:
		SerializeTableScan(serializer, CastExact<PhysicalTableScan>(op), state);
		break;
	case PhysicalOperatorType::COLUMN_DATA_SCAN:
		SerializeColumnDataScan(serializer, CastExact<PhysicalColumnDataScan>(op));
		break;
	case PhysicalOperatorType::EXPRESSION_SCAN:
		serializer.WriteProperty(200, "expressions", CastExact<PhysicalExpressionScan>(op).expressions);
		break;
	case PhysicalOperatorType::DUMMY_SCAN:
		CastExact<PhysicalDummyScan>(op);
		break;
	case PhysicalOperatorType::EMPTY_RESULT:
		CastExact<PhysicalEmptyResult>(op);
		break;
	case PhysicalOperatorType::FILTER:
		serializer.WriteProperty(200, "expression", CastExact<PhysicalFilter>(op).expression);
		break;
	case PhysicalOperatorType::PROJECTION:
		serializer.WriteProperty(200, "select_list", CastExact<PhysicalProjection>(op).select_list);
		break;
	case PhysicalOperatorType::UNNEST:
		serializer.WriteProperty(200, "select_list", CastExact<PhysicalUnnest>(op).select_list);
		break;
	case PhysicalOperatorType::UNION:
		serializer.WriteProperty(200, "allow_out_of_order", CastExact<PhysicalUnion>(op).allow_out_of_order);
		break;
	case PhysicalOperatorType::HASH_JOIN:
		SerializeHashJoin(serializer, CastExact<PhysicalHashJoin>(op), state);
		break;
	case PhysicalOperatorType::NESTED_LOOP_JOIN: {
		auto &join = CastExact<PhysicalNestedLoopJoin>(op);
		SerializeComparisonJoin(serializer, join, state);
		serializer.WriteProperty(205, "mark_projection_map", join.mark_projection_map);
		serializer.WriteProperty(206, "track_unknown", join.track_unknown);
		break;
	}
	case PhysicalOperatorType::PIECEWISE_MERGE_JOIN:
		SerializeRangeJoin(serializer, CastExact<PhysicalPiecewiseMergeJoin>(op), state);
		break;
	case PhysicalOperatorType::IE_JOIN:
		SerializeRangeJoin(serializer, CastExact<PhysicalIEJoin>(op), state);
		break;
	case PhysicalOperatorType::ASOF_JOIN:
		SerializeAsOfJoin(serializer, CastExact<PhysicalAsOfJoin>(op), state);
		break;
	case PhysicalOperatorType::BLOCKWISE_NL_JOIN: {
		auto &join = CastExact<PhysicalBlockwiseNLJoin>(op);
		serializer.WriteProperty(200, "join_type", join.join_type);
		serializer.WriteProperty(201, "condition", join.condition);
		break;
	}
	case PhysicalOperatorType::CROSS_PRODUCT:
		CastExact<PhysicalCrossProduct>(op);
		break;
	case PhysicalOperatorType::HASH_GROUP_BY:
		SerializeHashAggregate(serializer, CastExact<PhysicalHashAggregate>(op));
		break;
	case PhysicalOperatorType::PERFECT_HASH_GROUP_BY:
		SerializePerfectHashAggregate(serializer, CastExact<PhysicalPerfectHashAggregate>(op));
		break;
	case PhysicalOperatorType::UNGROUPED_AGGREGATE: {
		auto &aggregate = CastExact<PhysicalUngroupedAggregate>(op);
		serializer.WriteProperty(200, "aggregates", aggregate.aggregates);
		serializer.WriteProperty(201, "distinct_validity", aggregate.distinct_validity);
		break;
	}
	case PhysicalOperatorType::LIMITED_DISTINCT: {
		auto &distinct = CastExact<PhysicalLimitedDistinct>(op);
		serializer.WriteProperty(200, "groups", distinct.groups);
		serializer.WriteProperty(201, "aggregates", distinct.aggregates);
		serializer.WriteProperty(202, "limit", distinct.limit);
		break;
	}
	case PhysicalOperatorType::WINDOW:
		SerializeWindow(serializer, CastExact<PhysicalWindow>(op));
		break;
	case PhysicalOperatorType::STREAMING_WINDOW:
		serializer.WriteProperty(200, "select_list", CastExact<PhysicalStreamingWindow>(op).select_list);
		break;
	case PhysicalOperatorType::ORDER_BY: {
		auto &order = CastExact<PhysicalOrder>(op);
		SerializeOrders(serializer, 200, "orders", order.orders);
		serializer.WriteProperty(201, "projections", order.projections);
		serializer.WriteProperty(202, "is_index_sort", order.is_index_sort);
		break;
	}
	case PhysicalOperatorType::TOP_N:
		SerializeTopN(serializer, CastExact<PhysicalTopN>(op), state);
		break;
	case PhysicalOperatorType::LIMIT: {
		auto &limit = CastExact<PhysicalLimit>(op);
		serializer.WriteProperty(200, "limit_val", limit.limit_val);
		serializer.WriteProperty(201, "offset_val", limit.offset_val);
		break;
	}
	case PhysicalOperatorType::STREAMING_LIMIT: {
		auto &limit = CastExact<PhysicalStreamingLimit>(op);
		serializer.WriteProperty(200, "limit_val", limit.limit_val);
		serializer.WriteProperty(201, "offset_val", limit.offset_val);
		serializer.WriteProperty(202, "parallel", limit.parallel);
		break;
	}
	case PhysicalOperatorType::SECURE_VIEW: {
		auto &view = CastExact<PhysicalSecureView>(op);
		serializer.WriteProperty(200, "view_name", view.view_name);
		serializer.WriteProperty(201, "pushed_filters", view.pushed_filters);
		break;
	}
	case PhysicalOperatorType::COPY_TO_FILE:
		SerializeCopyToFile(serializer, CastExact<PhysicalCopyToFile>(op));
		break;
	default:
		throw NotImplementedException("Physical plan codec: operator %s has no codec", op.GetName());
	}
}

//! Reads the fields of the operator itself, and adds it to the plan. It gets its children here only if its constructor
//! takes them
PhysicalOperator &DeserializeOperator(Deserializer &deserializer, OperatorFields &op, PhysicalPlanReadState &state) {
	auto &plan = state.plan;
	switch (op.type) {
	case PhysicalOperatorType::TABLE_SCAN:
		return DeserializeTableScan(deserializer, op, state);
	case PhysicalOperatorType::COLUMN_DATA_SCAN:
		return DeserializeColumnDataScan(deserializer, op, plan);
	case PhysicalOperatorType::EXPRESSION_SCAN:
		return DeserializeExpressionScan(deserializer, op, plan);
	case PhysicalOperatorType::DUMMY_SCAN:
		return plan.Make<PhysicalDummyScan>(std::move(op.types), op.estimated_cardinality);
	case PhysicalOperatorType::EMPTY_RESULT:
		return plan.Make<PhysicalEmptyResult>(std::move(op.types), op.estimated_cardinality);
	case PhysicalOperatorType::FILTER: {
		vector<unique_ptr<Expression>> select_list;
		select_list.push_back(DeserializeExpression(deserializer, 200, "expression"));
		return plan.Make<PhysicalFilter>(std::move(op.types), std::move(select_list), op.estimated_cardinality);
	}
	case PhysicalOperatorType::PROJECTION: {
		auto select_list = DeserializeExpressions(deserializer, 200, "select_list");
		return plan.Make<PhysicalProjection>(std::move(op.types), std::move(select_list), op.estimated_cardinality);
	}
	case PhysicalOperatorType::UNNEST: {
		auto select_list = DeserializeExpressions(deserializer, 200, "select_list", ExpressionClass::BOUND_UNNEST);
		if (select_list.empty()) {
			throw SerializationException("Physical plan codec: unnest has no expressions");
		}
		return plan.Make<PhysicalUnnest>(std::move(op.types), std::move(select_list), op.estimated_cardinality);
	}
	case PhysicalOperatorType::UNION: {
		auto allow_out_of_order = deserializer.ReadProperty<bool>(200, "allow_out_of_order");
		ArenaLinkedList<reference<PhysicalOperator>> children(plan.ArenaRef());
		for (auto &child : op.children) {
			children.push_back(child);
		}
		return plan.Make<PhysicalUnion>(std::move(op.types), children, op.estimated_cardinality, allow_out_of_order);
	}
	case PhysicalOperatorType::HASH_JOIN:
		return DeserializeHashJoin(deserializer, op, state);
	case PhysicalOperatorType::NESTED_LOOP_JOIN: {
		auto &join = DeserializeComparisonJoin<PhysicalNestedLoopJoin>(deserializer, op, state);
		join.mark_projection_map = deserializer.ReadProperty<vector<idx_t>>(205, "mark_projection_map");
		join.track_unknown = deserializer.ReadProperty<bool>(206, "track_unknown");
		return join;
	}
	case PhysicalOperatorType::PIECEWISE_MERGE_JOIN:
		return DeserializeRangeJoin<PhysicalPiecewiseMergeJoin>(deserializer, op, state);
	case PhysicalOperatorType::IE_JOIN:
		return DeserializeRangeJoin<PhysicalIEJoin>(deserializer, op, state);
	case PhysicalOperatorType::ASOF_JOIN:
		return DeserializeAsOfJoin(deserializer, op, state);
	case PhysicalOperatorType::BLOCKWISE_NL_JOIN: {
		auto join_type = deserializer.ReadProperty<JoinType>(200, "join_type");
		if (join_type == JoinType::MARK || join_type == JoinType::SINGLE) {
			throw SerializationException("Physical plan codec: unsupported blockwise nested loop join type");
		}
		auto condition = DeserializeExpression(deserializer, 201, "condition");
		return plan.Make<PhysicalBlockwiseNLJoin>(std::move(op.types), op.children[0], op.children[1],
		                                          std::move(condition), join_type, op.estimated_cardinality);
	}
	case PhysicalOperatorType::CROSS_PRODUCT:
		return plan.Make<PhysicalCrossProduct>(std::move(op.types), op.children[0], op.children[1],
		                                       op.estimated_cardinality);
	case PhysicalOperatorType::HASH_GROUP_BY:
		return DeserializeHashAggregate(deserializer, op, plan);
	case PhysicalOperatorType::PERFECT_HASH_GROUP_BY:
		return DeserializePerfectHashAggregate(deserializer, op, plan);
	case PhysicalOperatorType::UNGROUPED_AGGREGATE: {
		const idx_t child_columns = op.children[0].get().types.size();
		auto aggregates = DeserializeExpressions(deserializer, 200, "aggregates", ExpressionClass::BOUND_AGGREGATE);
		for (const auto &expr : aggregates) {
			auto &aggr = expr->Cast<BoundAggregateExpression>();
			if (!aggr.IsDistinct()) {
				continue;
			}
			for (const auto &child : aggr.GetChildren()) {
				if (!child || child->GetExpressionClass() != ExpressionClass::BOUND_REF ||
				    child->Cast<BoundReferenceExpression>().Index() >= child_columns) {
					throw SerializationException(
					    "Physical plan codec: distinct ungrouped aggregate argument is not a valid column");
				}
			}
		}
		auto distinct_validity = deserializer.ReadProperty<TupleDataValidityType>(201, "distinct_validity");
		return plan.Make<PhysicalUngroupedAggregate>(std::move(op.types), std::move(aggregates),
		                                             op.estimated_cardinality, distinct_validity);
	}
	case PhysicalOperatorType::LIMITED_DISTINCT: {
		auto groups = DeserializeExpressions(deserializer, 200, "groups");
		auto aggregates = DeserializeExpressions(deserializer, 201, "aggregates", ExpressionClass::BOUND_AGGREGATE);
		auto limit = deserializer.ReadProperty<idx_t>(202, "limit");
		return plan.Make<PhysicalLimitedDistinct>(std::move(op.types), std::move(groups), std::move(aggregates), limit,
		                                          op.estimated_cardinality);
	}
	case PhysicalOperatorType::WINDOW:
		return DeserializeWindow(deserializer, op, plan);
	case PhysicalOperatorType::STREAMING_WINDOW: {
		auto select_list = DeserializeExpressions(deserializer, 200, "select_list", ExpressionClass::BOUND_WINDOW);
		return plan.Make<PhysicalStreamingWindow>(std::move(op.types), std::move(select_list),
		                                          op.estimated_cardinality);
	}
	case PhysicalOperatorType::ORDER_BY:
		return DeserializeOrder(deserializer, op, plan);
	case PhysicalOperatorType::TOP_N:
		return DeserializeTopN(deserializer, op, state);
	case PhysicalOperatorType::LIMIT: {
		auto limit_val = deserializer.ReadProperty<BoundLimitNode>(200, "limit_val");
		auto offset_val = deserializer.ReadProperty<BoundLimitNode>(201, "offset_val");
		return plan.Make<PhysicalLimit>(std::move(op.types), std::move(limit_val), std::move(offset_val),
		                                op.estimated_cardinality);
	}
	case PhysicalOperatorType::STREAMING_LIMIT: {
		auto limit_val = deserializer.ReadProperty<BoundLimitNode>(200, "limit_val");
		auto offset_val = deserializer.ReadProperty<BoundLimitNode>(201, "offset_val");
		auto parallel = deserializer.ReadProperty<bool>(202, "parallel");
		return plan.Make<PhysicalStreamingLimit>(std::move(op.types), std::move(limit_val), std::move(offset_val),
		                                         op.estimated_cardinality, parallel);
	}
	case PhysicalOperatorType::SECURE_VIEW: {
		auto view_name = deserializer.ReadProperty<string>(200, "view_name");
		auto pushed_filters = deserializer.ReadProperty<vector<string>>(201, "pushed_filters");
		return plan.Make<PhysicalSecureView>(op.children[0], std::move(view_name), std::move(pushed_filters),
		                                     op.estimated_cardinality);
	}
	case PhysicalOperatorType::COPY_TO_FILE:
		return DeserializeCopyToFile(deserializer, op, plan);
	default:
		throw SerializationException("Physical plan codec: operator %s has no codec",
		                             PhysicalOperatorToString(op.type));
	}
}

bool HasChildCount(PhysicalOperatorType type, idx_t count) {
	switch (type) {
	case PhysicalOperatorType::TABLE_SCAN:
	case PhysicalOperatorType::COLUMN_DATA_SCAN:
	case PhysicalOperatorType::DUMMY_SCAN:
	case PhysicalOperatorType::EMPTY_RESULT:
		return count == 0;
	case PhysicalOperatorType::UNION:
		// the optimizer removes branches without rows
		return count >= 1;
	case PhysicalOperatorType::HASH_JOIN:
	case PhysicalOperatorType::NESTED_LOOP_JOIN:
	case PhysicalOperatorType::PIECEWISE_MERGE_JOIN:
	case PhysicalOperatorType::IE_JOIN:
	case PhysicalOperatorType::ASOF_JOIN:
	case PhysicalOperatorType::BLOCKWISE_NL_JOIN:
	case PhysicalOperatorType::CROSS_PRODUCT:
		return count == 2;
	default:
		return count == 1;
	}
}

//! Lists the operators with every operator after its children
void CollectOperators(const PhysicalOperator &op, vector<const_reference<PhysicalOperator>> &operators) {
	for (auto &child : op.children) {
		CollectOperators(child.get(), operators);
	}
	operators.push_back(op);
}

} // namespace

void PhysicalPlanCodec::Serialize(ClientContext &context, const PhysicalOperator &root, WriteStream &stream) {
	vector<const_reference<PhysicalOperator>> operators;
	CollectOperators(root, operators);

	PhysicalPlanWriteState state;
	SerializationOptions options;
	options.storage_compatibility = StorageCompatibility::Latest();
	BinarySerializer serializer(stream, options);
	serializer.GetSerializationData().Set<ClientContext &>(context);
	serializer.GetSerializationData().SetCustom(state.functions);
	serializer.Begin();
	serializer.WriteList(100, "operators", operators.size(), [&](Serializer::List &list, idx_t i) {
		auto &op = operators[i].get();
		list.WriteObject([&](Serializer &object) {
			object.WriteProperty(100, "type", op.type);
			object.WriteProperty(101, "types", op.types);
			object.WriteProperty(102, "estimated_cardinality", op.estimated_cardinality);
			object.WriteProperty(103, "child_count", op.children.size());
			SerializeOperator(object, op, state);
		});
	});
	serializer.End();
}

PhysicalOperator &PhysicalPlanCodec::Deserialize(ClientContext &context, ReadStream &stream, PhysicalPlan &plan,
                                                 bound_parameter_map_t &parameters) {
	PhysicalPlanReadState state(plan);
	BinaryDeserializer deserializer(stream);
	deserializer.SetMaxNestingLevel(MAX_NESTING_LEVEL);
	deserializer.Set<ClientContext &>(context);
	deserializer.Set<bound_parameter_map_t &>(parameters);
	deserializer.GetSerializationData().SetCustom(state.functions);

	// the operators that are not the child of another one yet
	vector<reference<PhysicalOperator>> roots;
	deserializer.Begin();
	deserializer.ReadList(100, "operators", [&](Deserializer::List &list, idx_t) {
		list.ReadObject([&](Deserializer &object) {
			OperatorFields fields;
			fields.type = object.ReadProperty<PhysicalOperatorType>(100, "type");
			fields.types = object.ReadProperty<vector<LogicalType>>(101, "types");
			fields.estimated_cardinality = object.ReadProperty<idx_t>(102, "estimated_cardinality");
			auto child_count = object.ReadProperty<idx_t>(103, "child_count");
			if (child_count > roots.size() || !HasChildCount(fields.type, child_count)) {
				throw SerializationException("Physical plan codec: operator %s with %llu children",
				                             PhysicalOperatorToString(fields.type), child_count);
			}
			const auto first_child = roots.end() - NumericCast<int64_t>(child_count);
			fields.children.assign(first_child, roots.end());
			roots.erase(first_child, roots.end());
			auto &op = DeserializeOperator(object, fields, state);
			if (op.children.empty()) {
				for (auto &child : fields.children) {
					op.children.push_back(child);
				}
			}
			roots.push_back(op);
		});
	});
	deserializer.End();
	if (roots.size() != 1) {
		throw SerializationException("Physical plan codec: a plan with %llu roots", roots.size());
	}
	return roots[0];
}

void PhysicalPlanCodec::Verify(ClientContext &context, PreparedStatementData &statement) {
	auto &original = statement.physical_plan->Root();
	auto &allocator = Allocator::Get(context);
	auto restored = make_uniq<PhysicalPlan>(allocator);
	MemoryStream encoded(allocator);
	try {
		Serialize(context, original, encoded);
		encoded.Rewind();
		restored->SetRoot(Deserialize(context, encoded, *restored, statement.value_map));
	} catch (std::exception &ex) {
		switch (ErrorData(ex).Type()) {
		case ExceptionType::NOT_IMPLEMENTED:
		// extensions can put functions into a plan that are not in the catalog
		case ExceptionType::CATALOG:
			return;
		default:
			throw;
		}
	}
	auto original_text = original.ToString();
	auto restored_text = restored->Root().ToString();
	if (restored_text != original_text) {
		throw InternalException("Physical plan codec: the restored plan differs\nOriginal:\n%s\nRestored:\n%s",
		                        original_text, restored_text);
	}
	restored->Root().Verify();
	statement.physical_plan = std::move(restored);
}

} // namespace duckdb
