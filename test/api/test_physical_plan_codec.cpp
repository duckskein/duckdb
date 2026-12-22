#include "catch.hpp"
#include "test_helpers.hpp"

#include "duckdb/common/serializer/binary_deserializer.hpp"
#include "duckdb/common/serializer/binary_serializer.hpp"
#include "duckdb/common/serializer/memory_stream.hpp"
#include "duckdb/execution/operator/aggregate/physical_hash_aggregate.hpp"
#include "duckdb/execution/operator/aggregate/physical_perfecthash_aggregate.hpp"
#include "duckdb/execution/operator/aggregate/physical_ungrouped_aggregate.hpp"
#include "duckdb/execution/operator/aggregate/physical_window.hpp"
#include "duckdb/execution/operator/join/physical_blockwise_nl_join.hpp"
#include "duckdb/execution/operator/projection/physical_unnest.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/optimizer/optimizer_extension.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/common/multi_file/multi_file_list.hpp"
#include "duckdb/common/multi_file/multi_file_states.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/execution/operator/join/physical_hash_join.hpp"
#include "duckdb/execution/operator/order/physical_top_n.hpp"
#include "duckdb/execution/operator/projection/physical_projection.hpp"
#include "duckdb/execution/operator/scan/physical_empty_result.hpp"
#include "duckdb/execution/operator/scan/physical_table_scan.hpp"
#include "duckdb/execution/physical_plan_codec.hpp"
#include "duckdb/execution/physical_plan_generator.hpp"
#include "duckdb/main/client_config.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "duckdb/optimizer/optimizer.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/filter/table_filter_functions.hpp"
#include "duckdb/planner/planner.hpp"

#include <filesystem>

using namespace duckdb;

namespace {

//! Plans a query the way the client context does
unique_ptr<PhysicalPlan> PlanQuery(ClientContext &context, const string &query) {
	Parser parser(context);
	parser.ParseQuery(query);
	Planner planner(context);
	planner.CreatePlan(std::move(parser.statements[0]));
	Optimizer optimizer(*planner.binder, context);
	return PhysicalPlanGenerator(context).Plan(optimizer.Optimize(std::move(planner.plan)));
}

vector<data_t> Encode(ClientContext &context, const PhysicalOperator &root) {
	MemoryStream stream;
	PhysicalPlanCodec::Serialize(context, root, stream);
	return vector<data_t>(stream.GetData(), stream.GetData() + stream.GetPosition());
}

unique_ptr<PhysicalPlan> Decode(ClientContext &context, vector<data_t> bytes) {
	MemoryStream stream(bytes.data(), bytes.size());
	auto plan = make_uniq<PhysicalPlan>(Allocator::Get(context));
	bound_parameter_map_t parameters;
	plan->SetRoot(PhysicalPlanCodec::Deserialize(context, stream, *plan, parameters));
	return plan;
}

//! The rows of a result as text, sorted, since most of the queries do not define an order
vector<string> SortedRows(QueryResult &result) {
	vector<string> rows;
	while (true) {
		auto chunk = result.FetchRaw();
		if (!chunk || chunk->size() == 0) {
			break;
		}
		for (idx_t row_idx = 0; row_idx < chunk->size(); row_idx++) {
			string row;
			for (idx_t col_idx = 0; col_idx < chunk->ColumnCount(); col_idx++) {
				row += chunk->GetValue(col_idx, row_idx).ToString() + "|";
			}
			rows.push_back(std::move(row));
		}
	}
	std::sort(rows.begin(), rows.end());
	return rows;
}

void CollectOperators(PhysicalOperator &op, vector<reference<PhysicalOperator>> &operators) {
	operators.push_back(op);
	for (auto &child : op.children) {
		CollectOperators(child.get(), operators);
	}
}

template <class T>
vector<reference<T>> FindOperators(PhysicalOperator &root) {
	vector<reference<PhysicalOperator>> operators;
	CollectOperators(root, operators);
	vector<reference<T>> result;
	for (auto &op : operators) {
		if (op.get().type == T::TYPE) {
			result.push_back(op.get().Cast<T>());
		}
	}
	return result;
}

//! The optimizers that plan operators or scans without a codec, which the queries below are not about
const char *const DISABLED_OPTIMIZERS = "SET disabled_optimizers = 'aggregate_function_rewriter, "
                                        "grouping_sets, common_subplan, row_group_pruner'";

//! Requires a query to give the rows that it gives with a stock plan after its plan was encoded and restored, which
//! also compares the plans. Returns the types of the operators of the plan
set<PhysicalOperatorType> RequireRestore(Connection &con, const string &query) {
	INFO(query);
	set<PhysicalOperatorType> types;
	con.context->RunFunctionInTransaction([&]() {
		auto plan = PlanQuery(*con.context, query);
		// the verification below skips the plans that have no codec
		REQUIRE_NOTHROW(Decode(*con.context, Encode(*con.context, plan->Root())));
		vector<reference<PhysicalOperator>> operators;
		CollectOperators(plan->Root(), operators);
		for (auto &op : operators) {
			types.insert(op.get().type);
		}
	});
	auto expected = con.Query(query);
	REQUIRE_NO_FAIL(*expected);
	REQUIRE_NO_FAIL(con.Query("SET debug_verify_physical_plan_codec = true"));
	auto actual = con.Query(query);
	REQUIRE_NO_FAIL(con.Query("RESET debug_verify_physical_plan_codec"));
	REQUIRE_NO_FAIL(*actual);
	REQUIRE(SortedRows(*actual) == SortedRows(*expected));
	return types;
}

//! The function returns the type of the variable "type", if there is one
unique_ptr<FunctionData> BindTypeOfVariable(BindScalarFunctionInput &input) {
	Value value;
	if (ClientConfig::GetConfig(input.GetClientContext()).GetUserVariable(Identifier("type"), value)) {
		input.GetBoundFunction().SetReturnType(value.type());
	}
	return nullptr;
}

void RequireNotImplemented(Connection &con, const string &query, const string &message) {
	INFO(query);
	con.context->RunFunctionInTransaction([&]() {
		auto plan = PlanQuery(*con.context, query);
		string error;
		try {
			Encode(*con.context, plan->Root());
		} catch (const NotImplementedException &ex) {
			error = ErrorData(ex).RawMessage();
		}
		REQUIRE_THAT(error, Catch::Contains(message));
	});
}

//! The filter data of a Top-N dynamic filter in a table filter expression, which can be wrapped into optional filters
shared_ptr<DynamicFilterData> FindDynamicFilter(const Expression &expr) {
	shared_ptr<DynamicFilterData> result;
	if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
		auto &function = expr.Cast<BoundFunctionExpression>();
		auto &name = function.Function().GetName();
		if (name == DynamicFilterScalarFun::NAME) {
			return function.BindInfo()->Cast<DynamicFilterFunctionData>().filter_data;
		}
		if (name == OptionalFilterScalarFun::NAME) {
			return FindDynamicFilter(*function.BindInfo()->Cast<OptionalFilterFunctionData>().child_filter_expr);
		}
	}
	ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
		if (!result) {
			result = FindDynamicFilter(child);
		}
	});
	return result;
}

//! The Top-N filter data that the table filters of a scan apply
shared_ptr<DynamicFilterData> FindAppliedDynamicFilter(const PhysicalTableScan &scan) {
	if (!scan.table_filters) {
		return nullptr;
	}
	for (auto &entry : *scan.table_filters) {
		auto &filter = entry.Filter();
		if (filter.filter_type == TableFilterType::EXPRESSION_FILTER) {
			auto applied = FindDynamicFilter(*filter.Cast<ExpressionFilter>().expr);
			if (applied) {
				return applied;
			}
		}
	}
	return nullptr;
}

//! The functions that a query selects, from the projection on top of its plan
vector<reference<BoundFunctionExpression>> SelectedFunctions(PhysicalPlan &plan) {
	vector<reference<BoundFunctionExpression>> result;
	for (auto &expr : plan.Root().Cast<PhysicalProjection>().select_list) {
		result.push_back(expr->Cast<BoundFunctionExpression>());
	}
	return result;
}

} // namespace

TEST_CASE("Test that the physical plan codec restores operators", "[api][physical_plan_codec]") {
	DuckDB db(nullptr);
	Connection con(db);
	REQUIRE_NO_FAIL(con.Query("CREATE TABLE t AS SELECT i AS a, i % 7 AS b, 'v' || i AS c FROM range(10000) r(i)"));
	REQUIRE_NO_FAIL(con.Query("CREATE TABLE u AS SELECT i AS k, i % 3 AS g FROM range(500) r(i)"));
	REQUIRE_NO_FAIL(con.Query("CREATE TABLE p AS SELECT (i % 5) - 2 AS small, (i % 3)::TINYINT AS tiny, "
	                          "CASE WHEN i % 4 = 0 THEN NULL ELSE i % 9 END AS nullable FROM range(5000) r(i)"));
	REQUIRE_NO_FAIL(con.Query("CREATE SECURE VIEW s AS SELECT a, b FROM t WHERE b < 5"));
	REQUIRE_NO_FAIL(con.Query("SET merge_join_threshold = 0"));
	REQUIRE_NO_FAIL(con.Query(DISABLED_OPTIMIZERS));
	const vector<pair<PhysicalOperatorType, string>> queries {
	    {PhysicalOperatorType::TABLE_SCAN, "SELECT c FROM t WHERE a BETWEEN 100 AND 200 AND b IN (1, 2)"},
	    {PhysicalOperatorType::FILTER, "SELECT a FROM t WHERE b = 2 OR c LIKE 'v1%'"},
	    {PhysicalOperatorType::PROJECTION, "SELECT least(a, 5000), greatest(c, 'v5'), a + 1, -a FROM t"},
	    {PhysicalOperatorType::PERFECT_HASH_GROUP_BY, "SELECT b, count(*), min(c), max(a) FROM t GROUP BY b"},
	    // the smallest group is negative, or the groups contain NULLs
	    {PhysicalOperatorType::PERFECT_HASH_GROUP_BY, "SELECT small, tiny, count(*) FROM p GROUP BY ALL"},
	    {PhysicalOperatorType::PERFECT_HASH_GROUP_BY, "SELECT nullable, sum(small) FROM p GROUP BY nullable"},
	    {PhysicalOperatorType::HASH_GROUP_BY, "SELECT c, count(*) FROM t WHERE a < 100 GROUP BY c"},
	    {PhysicalOperatorType::HASH_GROUP_BY, "SELECT b, count(DISTINCT a) FILTER (WHERE a > 10) FROM t GROUP BY b"},
	    {PhysicalOperatorType::HASH_GROUP_BY, "SELECT b, c, GROUPING(b), sum(a) FROM t GROUP BY CUBE (b, c)"},
	    {PhysicalOperatorType::UNGROUPED_AGGREGATE, "SELECT count(*), min(a), max(c) FILTER (WHERE b = 3) FROM t"},
	    {PhysicalOperatorType::LIMITED_DISTINCT, "SELECT count(*) FROM (SELECT DISTINCT b FROM t LIMIT 3)"},
	    // hash joins: a filter that the join pushes into the scan, an inequality and a residual predicate
	    {PhysicalOperatorType::HASH_JOIN, "SELECT t.a, u.g FROM t JOIN u ON t.a = u.k"},
	    {PhysicalOperatorType::HASH_JOIN, "SELECT t.b, count(*) FROM t JOIN u ON t.a = u.k AND t.b < u.g GROUP BY t.b"},
	    {PhysicalOperatorType::HASH_JOIN, "SELECT t.a, u.g FROM t LEFT JOIN u ON t.a = u.k AND (t.b = u.g OR t.b > 3)"},
	    {PhysicalOperatorType::HASH_JOIN, "SELECT a FROM t WHERE a NOT IN (SELECT k FROM u)"},
	    // a hash join that counts the values and the NULLs of each group of a correlated subquery
	    {PhysicalOperatorType::HASH_JOIN, "SELECT a, a IN (SELECT nullif(k, 7) FROM u WHERE g = b) FROM t"},
	    {PhysicalOperatorType::NESTED_LOOP_JOIN, "SELECT * FROM t JOIN u ON t.c <> u.g::VARCHAR WHERE a < 9 AND k < 9"},
	    {PhysicalOperatorType::PIECEWISE_MERGE_JOIN, "SELECT count(*) FROM t JOIN u ON t.a < u.k"},
	    {PhysicalOperatorType::IE_JOIN, "SELECT count(*) FROM t JOIN u ON t.a < u.k AND t.b > u.g WHERE t.a < 2000"},
	    {PhysicalOperatorType::BLOCKWISE_NL_JOIN, "SELECT count(*) FROM t JOIN u ON t.a + u.k = 10 OR t.b = u.g"},
	    {PhysicalOperatorType::ASOF_JOIN, "SELECT * FROM t ASOF JOIN u ON t.b = u.g AND t.a >= u.k"},
	    {PhysicalOperatorType::CROSS_PRODUCT, "SELECT t.a, u.k FROM t, u WHERE t.a < 3 AND u.k < 2"},
	    {PhysicalOperatorType::ORDER_BY, "SELECT a, c FROM t WHERE b < 3 ORDER BY b DESC NULLS FIRST, a"},
	    {PhysicalOperatorType::TOP_N, "SELECT a, c FROM t ORDER BY a DESC LIMIT 5 OFFSET 2"},
	    {PhysicalOperatorType::LIMIT, "SELECT a FROM t WHERE b = 2 OR c LIKE '%1%' LIMIT 7 OFFSET 3"},
	    {PhysicalOperatorType::STREAMING_LIMIT, "SELECT a FROM t LIMIT 7 OFFSET 3"},
	    {PhysicalOperatorType::WINDOW, "SELECT a, row_number() OVER (PARTITION BY b ORDER BY a) FROM t"},
	    {PhysicalOperatorType::STREAMING_WINDOW,
	     "SELECT a, sum(a) OVER (ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) FROM t"},
	    {PhysicalOperatorType::UNNEST, "SELECT unnest([a, b]) FROM t WHERE a < 3"},
	    {PhysicalOperatorType::COLUMN_DATA_SCAN, "SELECT * FROM (VALUES (1, 'x'), (2, NULL), (NULL, 'z')) v(i, s)"},
	    {PhysicalOperatorType::EXPRESSION_SCAN, "SELECT * FROM (VALUES (random() < 0), (random() >= 0)) v(x)"},
	    {PhysicalOperatorType::UNION, "SELECT a FROM t WHERE a < 3 UNION ALL SELECT k FROM u UNION ALL SELECT 42"},
	    {PhysicalOperatorType::DUMMY_SCAN, "SELECT 1, 'two'"},
	    {PhysicalOperatorType::EMPTY_RESULT, "SELECT a FROM t WHERE 1 = 0"},
	    {PhysicalOperatorType::SECURE_VIEW, "SELECT b, count(*) FROM s WHERE a > 100 GROUP BY b"},
	};
	for (auto &entry : queries) {
		auto types = RequireRestore(con, entry.second);
		INFO(PhysicalOperatorToString(entry.first) << " in " << entry.second);
		REQUIRE(types.count(entry.first) == 1);
	}
}

TEST_CASE("Test that a restored copy writes the same files", "[api][physical_plan_codec]") {
	DuckDB db(nullptr);
	Connection con(db);
	REQUIRE_NO_FAIL(con.Query("CREATE TABLE t AS SELECT i AS a, i % 3 AS b, 'v' || i AS c "
	                          "FROM range(10000) r(i)"));
	// what a reader sees of the files, their names and their layout
	auto describe = [&](const string &directory) {
		auto files = "'" + directory + "/**/*.pq'";
		string result;
		for (const string query :
		     {"SELECT sum(hash(d)) FROM (SELECT * FROM read_parquet(" + files + ", hive_partitioning = false)) d",
		      "SELECT DISTINCT replace(file_name, '" + directory +
		          "', '') AS name, row_group_num_rows, compression, "
		          "bloom_filter_length IS NULL FROM parquet_metadata(" +
		          files + ") ORDER BY ALL",
		      "SELECT DISTINCT decode(key), decode(value) FROM parquet_kv_metadata(" + files + ")"}) {
			auto rows = con.Query(query);
			REQUIRE_NO_FAIL(*rows);
			result += rows->ToString();
		}
		return result;
	};
	const vector<string> options {
	    "PER_THREAD_OUTPUT, ROW_GROUP_SIZE 2048, COMPRESSION zstd, KV_METADATA {'origin': 'codec'}",
	    "PARTITION_BY (b), WRITE_PARTITION_COLUMNS, WRITE_BLOOM_FILTER false, FILENAME_PATTERN 'part_{i}'",
	    "PARTITION_BY (b), HIVE_FILE_PATTERN false, ROW_GROUPS_PER_FILE 1, ROW_GROUP_SIZE 2048"};
	REQUIRE_NO_FAIL(con.Query("SET threads = 1"));
	for (idx_t i = 0; i < options.size(); i++) {
		INFO(options[i]);
		vector<string> files;
		for (const string verify : {"false", "true"}) {
			auto directory = TestCreatePath("physical_plan_codec_copy_" + to_string(i) + verify);
			REQUIRE_NO_FAIL(con.Query("SET debug_verify_physical_plan_codec = " + verify));
			auto result =
			    con.Query("COPY t TO '" + directory + "' (FORMAT parquet, FILE_EXTENSION 'pq', " + options[i] + ")");
			REQUIRE_NO_FAIL(*result);
			REQUIRE(CHECK_COLUMN(result, 0, {10000}));
			files.push_back(describe(directory));
		}
		REQUIRE(files[0] == files[1]);
	}

	RequireNotImplemented(con, "COPY t TO '" + TestCreatePath("physical_plan_codec_csv") + "' (FORMAT csv)",
	                      "copy function \"csv\"");
}

TEST_CASE("Test that the physical plan codec restores csv and parquet scans", "[api][physical_plan_codec]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto path = [](const string &name) {
		return TestCreatePath("physical_plan_codec_" + name);
	};
	REQUIRE_NO_FAIL(con.Query("CREATE TABLE t AS SELECT i AS a, i % 7 AS b, 'v' || i AS c, i / 3 AS d "
	                          "FROM range(3000) r(i)"));
	const vector<string> copies {
	    "COPY t TO '" + path("t.csv") + "'",
	    "COPY (SELECT a, c FROM t) TO '" + path("semicolon.csv") + "' (DELIMITER ';', HEADER false)",
	    "COPY (SELECT * FROM t WHERE a < 1000) TO '" + path("part_1.csv") + "'",
	    "COPY (SELECT * FROM t WHERE a >= 1000) TO '" + path("part_2.csv") + "'",
	    "COPY (SELECT a, b FROM t) TO '" + path("narrow.csv") + "'",
	    "COPY t TO '" + path("t.parquet") + "'",
	    "COPY (SELECT * FROM t WHERE a < 1000) TO '" + path("part_1.parquet") + "'",
	    "COPY (SELECT * FROM t WHERE a >= 1000) TO '" + path("part_2.parquet") + "'",
	    "COPY (SELECT a, c FROM t) TO '" + path("narrow.parquet") + "'",
	    "COPY t TO '" + path("hive") + "' (FORMAT parquet, PARTITION_BY (b))",
	    "COPY (SELECT a, {'x': a, 'y': {'z': b}} AS s FROM t) TO '" + path("struct.parquet") + "'",
	};
	for (auto &copy : copies) {
		REQUIRE_NO_FAIL(con.Query(copy));
	}

	const vector<string> queries {
	    // csv: a sniffed dialect, pushed down projections and filters, globs, union_by_name and explicit columns
	    "SELECT * FROM read_csv('" + path("t.csv") + "')",
	    "SELECT a, c FROM read_csv('" + path("t.csv") + "') WHERE a > 100 AND b = 2",
	    "SELECT * FROM read_csv('" + path("semicolon.csv") + "')",
	    "SELECT * FROM read_csv('" + path("part_*.csv") + "')",
	    "SELECT * FROM read_csv(['" + path("t.csv") + "', '" + path("narrow.csv") +
	        "'], union_by_name = true, filename = true)",
	    "SELECT a, d FROM read_csv('" + path("t.csv") +
	        "', columns = {'a': 'BIGINT', 'b': 'BIGINT', 'c': 'VARCHAR', 'd': 'DOUBLE'}, header = true, auto_detect = "
	        "false)",
	    // parquet: pushed down filters and expressions, globs, hive partitions, virtual columns and union_by_name
	    "SELECT * FROM read_parquet('" + path("t.parquet") + "')",
	    "SELECT a FROM read_parquet('" + path("t.parquet") + "') WHERE b = 3 AND a < 2000",
	    "SELECT strlen(c) FROM read_parquet('" + path("t.parquet") + "')",
	    "SELECT * FROM read_parquet('" + path("part_*.parquet") + "')",
	    "SELECT a, b FROM read_parquet('" + path("hive") + "/**/*.parquet', hive_partitioning = true) WHERE b > 4",
	    "SELECT a, file_row_number FROM read_parquet('" + path("t.parquet") + "', file_row_number = true)",
	    "SELECT * FROM read_parquet(['" + path("t.parquet") + "', '" + path("narrow.parquet") +
	        "'], union_by_name = true)",
	    // a schema given up front: the files are mapped onto it instead of determining it
	    "SELECT * FROM read_parquet('" + path("t.parquet") +
	        "', schema = map {'a': {'name': 'a', 'type': 'DOUBLE', 'default_value': NULL}, 'c': {'name': 'c', 'type': "
	        "'VARCHAR', 'default_value': NULL}})",
	    // pushed down filters on the fields of a struct
	    "SELECT a, s FROM read_parquet('" + path("struct.parquet") + "') WHERE s.x > 100 AND s.y.z = 3",
	};
	for (auto &query : queries) {
		RequireRestore(con, query);
	}
}

TEST_CASE("Test that the physical plan codec restores functions", "[api][physical_plan_codec]") {
	DuckDB db(nullptr);
	Connection con(db);
	REQUIRE_NO_FAIL(con.Query("CREATE TABLE t AS SELECT i AS a, i % 7 AS b, 'v' || i AS c, [i, i + 1] AS l, "
	                          "union_value(n := i)::UNION(n BIGINT, s VARCHAR) AS un, "
	                          "{'k': i, 'items': [i, 2 * i]}::VARIANT AS va, "
	                          "TIMESTAMPTZ '2024-03-09 12:00:00+00' + INTERVAL (i) HOUR AS ts FROM range(1000) r(i)"));
	const vector<string> queries {
	    "SELECT least(a, 500), greatest(c, 'v5'), least(l, [3, 4]) FROM t",
	    "SELECT printf('%d-%s', a, c), format('{}:{}', b, l) FROM t",
	    "SELECT l[2:], l[:1], c[2:3], array_slice(l, 1, 2, 1) FROM t",
	    "SELECT union_extract(un, 'n'), union_tag(un) FROM t",
	    "SELECT array_value(a, b), array_value(c, 'x') FROM t",
	    "SELECT variant_extract(va, 'k'), variant_extract(variant_extract(va, 'items'), 2) FROM t",
	    // the time zone and the calendar of functions on timestamps with time zones
	    "SELECT ts + INTERVAL (a) DAY, ts - INTERVAL 1 HOUR, age(ts, TIMESTAMPTZ '2000-01-01'), "
	    "date_diff('day', ts, ts + INTERVAL 3 DAY), date_trunc('month', ts), strftime(ts, '%Y-%m %Z') FROM t",
	    "SELECT generate_series(ts, ts + INTERVAL 2 DAY, INTERVAL 1 DAY), range(ts, ts + INTERVAL 1 DAY, "
	    "INTERVAL 6 HOUR) FROM t WHERE a < 10",
	    "SELECT year(ts), date_part('hour', ts), date_part(CASE WHEN a % 2 = 0 THEN 'day' ELSE 'minute' END, ts), "
	    "last_day(ts), monthname(ts), dayname(ts), time_bucket(INTERVAL 6 HOUR, ts) FROM t",
	    // formats of dates and timestamps, which binding parses
	    "SELECT strftime(ts::TIMESTAMP, '%Y-%m-%d %H'), strftime('%d/%m/%Y', ts::DATE), date_trunc('day', "
	    "ts::TIMESTAMP) "
	    "FROM t",
	    "SELECT strptime(c, 'v%n'), try_strptime(strftime(ts::TIMESTAMP, '%d.%m.%Y'), ['%Y-%m-%d', '%d.%m.%Y']) FROM t",
	    // the patterns and the options of regular expressions
	    "SELECT regexp_matches(c, 'V1.*', 'i'), regexp_full_match(c, 'v[0-9]+'), regexp_matches(c, c || '$') FROM t",
	    "SELECT regexp_replace(c, '[0-9]', 'x', 'g'), regexp_extract(c, 'v([0-9])([0-9])?', 2), "
	    "regexp_extract(c, '(?P<p>v)(?P<d>[0-9]+)', ['p', 'd']) FROM t",
	    "SELECT regexp_extract_all(c, '[0-9]'), regexp_extract_all(c, '(?P<d>[0-9])', ['d']) FROM t",
	    "SELECT list_resize(l, 3), list_resize(l, 1, 0) FROM t",
	    "SELECT round(d, 1), round(d, 0), round(d), round(a, -1), trunc(d, 1), round_even(d, 1), d / 3, d % 3, d * d "
	    "FROM (SELECT a, (a / 7)::DECIMAL(9, 3) AS d FROM t)",
	};
	for (auto &query : queries) {
		RequireRestore(con, query);
	}
}

TEST_CASE("Test that the physical plan codec restores the properties that binding has changed",
          "[api][physical_plan_codec]") {
	DuckDB db(nullptr);
	Connection con(db);
	REQUIRE_NO_FAIL(con.Query("SET TimeZone = 'UTC'"));
	REQUIRE_NO_FAIL(con.Query("CREATE TABLE t AS SELECT TIMESTAMPTZ '0001-01-01 00:00:00+00' + INTERVAL (i * 37 - "
	                          "40000) DAY AS ts FROM range(2000) r(i)"));

	// years skip 0, so date_trunc is not monotonic in all parts
	const vector<pair<string, Monotonicity>> parts {
	    {"month", Monotonicity::NON_DECREASING}, {"century", Monotonicity::UNKNOWN}, {"era", Monotonicity::UNKNOWN}};
	for (auto &part : parts) {
		INFO(part.first);
		con.context->RunFunctionInTransaction([&]() {
			auto plan = PlanQuery(*con.context, "SELECT date_trunc('" + part.first + "', ts) FROM t");
			auto bytes = Encode(*con.context, plan->Root());
			auto restored = Decode(*con.context, bytes);
			auto &expected = SelectedFunctions(*plan)[0].get().Function();
			auto &actual = SelectedFunctions(*restored)[0].get().Function();
			REQUIRE(expected.GetArgProperties(1).monotonicity == part.second);
			REQUIRE(actual.GetArgProperties(1).monotonicity == part.second);
			REQUIRE(actual.GetProperties() == expected.GetProperties());
		});
		// a scan skips row groups by the bounds of a monotonic function
		RequireRestore(con, "SELECT count(*) FROM t WHERE date_trunc('" + part.first +
		                        "', ts) < TIMESTAMPTZ '0001-01-01 00:00:00+00'");
	}
}

TEST_CASE("Test that the physical plan codec restores what the statistics have shown", "[api][physical_plan_codec]") {
	DuckDB db(nullptr);
	Connection con(db);
	REQUIRE_NO_FAIL(con.Query("CREATE TABLE t AS SELECT i AS a, i::UTINYINT AS b, 9223372036854775707 + i AS large "
	                          "FROM range(100) r(i)"));

	con.context->RunFunctionInTransaction([&]() {
		using callback_t = void (*)(DataChunk &, ExpressionState &, Vector &);
		auto plan = PlanQuery(*con.context, "SELECT a + 1, a - b, a * 2, b + b, large + 101, a / 0.5::DOUBLE FROM t");
		auto restored = Decode(*con.context, Encode(*con.context, plan->Root()));
		auto expected = SelectedFunctions(*plan);
		auto actual = SelectedFunctions(*restored);
		REQUIRE(actual.size() == expected.size());
		for (idx_t i = 0; i < expected.size(); i++) {
			INFO(expected[i].get().ToString());
			// only the sum of large values can leave the range of its type
			REQUIRE((expected[i].get().Function().GetErrorMode() == FunctionErrors::CANNOT_ERROR) == (i != 4));
			REQUIRE(actual[i].get().Function().GetProperties() == expected[i].get().Function().GetProperties());
			auto expected_callback = expected[i].get().Function().GetFunctionCallback();
			auto actual_callback = actual[i].get().Function().GetFunctionCallback();
			REQUIRE(*actual_callback.target<callback_t>() == *expected_callback.target<callback_t>());
		}

		plan = PlanQuery(*con.context, "SELECT sum(a) OVER (PARTITION BY b, a + 1 ORDER BY a) FROM t");
		restored = Decode(*con.context, Encode(*con.context, plan->Root()));
		auto &window =
		    FindOperators<PhysicalWindow>(plan->Root())[0].get().select_list[0]->Cast<BoundWindowExpression>();
		auto &restored_window =
		    FindOperators<PhysicalWindow>(restored->Root())[0].get().select_list[0]->Cast<BoundWindowExpression>();
		REQUIRE(window.PartitionsStats().size() == 2);
		REQUIRE(restored_window.PartitionsStats().size() == 2);
		for (idx_t i = 0; i < 2; i++) {
			REQUIRE(window.PartitionsStats()[i]);
			REQUIRE(restored_window.PartitionsStats()[i]);
			REQUIRE(restored_window.PartitionsStats()[i]->ToString() == window.PartitionsStats()[i]->ToString());
		}

		// Window frame endpoint statistics drive the skip-list vs sort-tree choice for sliding quantiles and MAD.
		plan = PlanQuery(
		    *con.context,
		    "SELECT mad(a::DOUBLE) OVER (PARTITION BY b ORDER BY a ROWS BETWEEN 100 PRECEDING AND CURRENT ROW), "
		    "median(a::DOUBLE) OVER (PARTITION BY b ORDER BY a ROWS BETWEEN 10 PRECEDING AND 5 FOLLOWING) FROM t");
		restored = Decode(*con.context, Encode(*con.context, plan->Root()));
		auto &orig_win = FindOperators<PhysicalWindow>(plan->Root())[0].get();
		auto &rest_win = FindOperators<PhysicalWindow>(restored->Root())[0].get();
		REQUIRE(orig_win.select_list.size() == 2);
		REQUIRE(rest_win.select_list.size() == 2);
		for (idx_t w = 0; w < 2; w++) {
			auto &expected_expr = orig_win.select_list[w]->Cast<BoundWindowExpression>();
			auto &actual_expr = rest_win.select_list[w]->Cast<BoundWindowExpression>();
			REQUIRE(expected_expr.ExprStats().size() == 2);
			REQUIRE(actual_expr.ExprStats().size() == 2);
			for (idx_t s = 0; s < 2; s++) {
				REQUIRE(static_cast<bool>(actual_expr.ExprStats()[s]) ==
				        static_cast<bool>(expected_expr.ExprStats()[s]));
				if (expected_expr.ExprStats()[s]) {
					REQUIRE(actual_expr.ExprStats()[s]->ToString() == expected_expr.ExprStats()[s]->ToString());
				}
			}
		}

		// Malformed expr_stats (truncated, unexpected endpoint stat, or mismatched type) must be rejected.
		auto &mad_expr = orig_win.select_list[0]->Cast<BoundWindowExpression>();
		auto saved_stats = std::move(mad_expr.ExprStatsMutable());
		mad_expr.ExprStatsMutable().push_back(saved_stats[0]->ToUnique());
		REQUIRE_THROWS_AS(Decode(*con.context, Encode(*con.context, plan->Root())), SerializationException);
		mad_expr.ExprStatsMutable().push_back(NumericStats::CreateUnknown(LogicalType::BIGINT).ToUnique());
		REQUIRE_THROWS_AS(Decode(*con.context, Encode(*con.context, plan->Root())), SerializationException);
		mad_expr.ExprStatsMutable().clear();
		mad_expr.ExprStatsMutable().push_back(NumericStats::CreateUnknown(LogicalType::DOUBLE).ToUnique());
		mad_expr.ExprStatsMutable().push_back(nullptr);
		REQUIRE_THROWS_AS(Decode(*con.context, Encode(*con.context, plan->Root())), SerializationException);
		mad_expr.ExprStatsMutable() = std::move(saved_stats);
		REQUIRE_NOTHROW(Decode(*con.context, Encode(*con.context, plan->Root())));
	});
	RequireRestore(con, "SELECT a + 1, a - b, a * 2, b + b FROM t");
	RequireRestore(con, "SELECT sum(a) OVER (PARTITION BY b ORDER BY a), sum(a) OVER (PARTITION BY a) FROM t");
	// the optimizer propagates the statistics of this window twice
	RequireRestore(con,
	               "SELECT a, lag(a) OVER (PARTITION BY b ORDER BY a) AS previous FROM t QUALIFY a - previous <> 2");

	REQUIRE_NO_FAIL(con.Query("SET debug_verify_physical_plan_codec = true"));
	REQUIRE_THAT(con.Query("SELECT large + 102 FROM t")->GetError(), Catch::Contains("Overflow in addition"));
}

TEST_CASE("Test that the physical plan codec keeps shared filters shared", "[api][physical_plan_codec]") {
	DuckDB db(nullptr);
	Connection con(db);
	REQUIRE_NO_FAIL(con.Query(DISABLED_OPTIMIZERS));
	REQUIRE_NO_FAIL(con.Query("CREATE TABLE t AS SELECT i AS a, i % 7 AS b, 'v' || i AS c FROM range(10000) r(i)"));
	REQUIRE_NO_FAIL(con.Query("CREATE TABLE u AS SELECT i AS k, i % 3 AS g FROM range(500) r(i)"));
	const vector<string> queries {
	    // filters that a join pushes into its probe side
	    "SELECT t.a FROM t JOIN u ON t.a = u.k",
	    "SELECT t.a, u.g FROM t JOIN u ON t.a = u.k AND t.b = u.g",
	    "SELECT t.c FROM t JOIN (SELECT k FROM u WHERE g = 1) v ON t.a = v.k",
	    // a scan whose filters several joins fill
	    "SELECT count(*) FROM t JOIN u ON t.a = u.k JOIN (SELECT k AS k2 FROM u WHERE g = 1) v ON t.a = v.k2",
	    "SELECT count(*) FROM t JOIN u u1 ON t.a = u1.k JOIN u u2 ON t.b = u2.g",
	    "SELECT t.b FROM t JOIN u u1 ON t.a = u1.k JOIN u u2 ON t.a = u2.k + 1",
	    // the filters of a Top-N
	    "SELECT a FROM t ORDER BY a DESC LIMIT 3",
	    "SELECT a, b FROM t ORDER BY b, a LIMIT 5",
	    "SELECT c FROM t ORDER BY c LIMIT 2",
	};
	for (auto &query : queries) {
		RequireRestore(con, query);
		con.context->RunFunctionInTransaction([&]() {
			auto &context = *con.context;
			auto plan = PlanQuery(context, query);
			auto bytes = Encode(context, plan->Root());
			auto restored = Decode(context, bytes);
			// every filter that a join pushes is applied by a scan of the restored plan, and none is filled yet
			auto scans = FindOperators<PhysicalTableScan>(restored->Root());
			auto applied = [&](const DynamicTableFilterSet &filters) {
				for (auto &scan : scans) {
					if (scan.get().dynamic_filters.get() == &filters) {
						return true;
					}
				}
				return false;
			};
			for (auto &join : FindOperators<PhysicalHashJoin>(restored->Root())) {
				if (!join.get().filter_pushdown) {
					continue;
				}
				for (auto &target : join.get().filter_pushdown->probe_info) {
					REQUIRE(applied(*target.dynamic_filters));
					REQUIRE(!target.dynamic_filters->HasFilters());
				}
			}
			for (auto &top_n : FindOperators<PhysicalTopN>(restored->Root())) {
				REQUIRE(top_n.get().dynamic_filter);
				REQUIRE(!top_n.get().dynamic_filter->initialized);
				bool shared = false;
				for (auto &scan : scans) {
					shared = shared || FindAppliedDynamicFilter(scan.get()) == top_n.get().dynamic_filter;
				}
				REQUIRE(shared);
			}
		});
	}
}

TEST_CASE("Test that a part of a plan has no filters for scans outside of it", "[api][physical_plan_codec]") {
	DuckDB db(nullptr);
	Connection con(db);
	REQUIRE_NO_FAIL(con.Query("CREATE TABLE t AS SELECT i AS a FROM range(10000) r(i)"));
	REQUIRE_NO_FAIL(con.Query("CREATE TABLE u AS SELECT i AS k FROM range(500) r(i)"));
	con.context->RunFunctionInTransaction([&]() {
		auto &context = *con.context;
		auto plan = PlanQuery(context, "SELECT t.a FROM t JOIN u ON t.a = u.k");
		auto &join = FindOperators<PhysicalHashJoin>(plan->Root()).at(0).get();
		REQUIRE(join.filter_pushdown->probe_info.size() == 1);

		// The rows of the probe side come from somewhere else.
		auto &probe = join.children[0].get();
		join.children[0] = plan->Make<PhysicalEmptyResult>(probe.types, probe.estimated_cardinality);
		auto restored = Decode(context, Encode(context, plan->Root()));
		auto &restored_join = FindOperators<PhysicalHashJoin>(restored->Root()).at(0).get();
		REQUIRE(restored_join.filter_pushdown->probe_info.empty());
		// The join uses the smallest and the largest key itself.
		REQUIRE(restored_join.filter_pushdown->min_max_aggregates.size() == 2);
	});
}

TEST_CASE("Test that the physical plan codec restores aggregates", "[api][physical_plan_codec]") {
	DuckDB db(nullptr);
	Connection con(db);
	REQUIRE_NO_FAIL(con.Query(DISABLED_OPTIMIZERS));
	REQUIRE_NO_FAIL(con.Query("CREATE TABLE t AS SELECT i AS a, i % 7 AS b, 'v' || (i % 13) AS c, "
	                          "(i / 100)::DECIMAL(10, 2) AS d FROM range(10000) r(i)"));
	const vector<string> queries {
	    // the parameters of quantiles
	    "SELECT b, quantile_cont(a, 0.25), quantile_disc(a, [0.1, 0.9]), median(d) FROM t GROUP BY b",
	    "SELECT approx_quantile(b, 0.5), mad(a) FROM t",
	    // separators and composite orders of the arguments
	    "SELECT b, string_agg(c, ', ' ORDER BY a DESC) FROM t GROUP BY b",
	    "SELECT b, list(a ORDER BY c DESC, a) FROM t WHERE a < 100 GROUP BY b",
	    "SELECT first(c ORDER BY a DESC) FROM t",
	    "SELECT arg_max(c, a) FROM t",
	    "SELECT histogram(b) FROM t",
	    "SELECT histogram(a, [10, 100, 1000]), histogram_exact(c, ['v1', 'v5']), histogram(d, [1.5, 50.5]) FROM t",
	    // the arguments that binding wraps into a collation
	    "SELECT max(c COLLATE nocase), min({'x': c COLLATE nocase}), arg_max(a, c COLLATE nocase, 2) FROM t",
	    "SELECT a FROM t WHERE hash(c COLLATE nocase) = hash('V1') AND c COLLATE nocase LIKE 'V%'",
	    // functions with several names
	    "SELECT dense_rank() OVER (ORDER BY b), mean(a) OVER (PARTITION BY b), lag(a, 2, 0) OVER (ORDER BY a) FROM t",
	    // exported states, nested states, and the aggregates that combine and finalize them
	    "SELECT b, sum(a) EXPORT_STATE, avg(d) EXPORT_STATE FROM t GROUP BY b",
	    "SELECT b, list(c) EXPORT_STATE, arg_max(c, a) EXPORT_STATE FROM t WHERE a < 100 GROUP BY b",
	    "SELECT finalize(combine(s, s)) FROM (SELECT sum(a) EXPORT_STATE AS s FROM t)",
	    "SELECT b, finalize(combine(s1, s2)) FROM (SELECT b, avg(d) EXPORT_STATE AS s1, avg(d) EXPORT_STATE AS s2 "
	    "FROM t GROUP BY b)",
	};
	for (auto &query : queries) {
		RequireRestore(con, query);
	}
}

TEST_CASE("Test that the physical plan codec refuses what it cannot restore", "[api][physical_plan_codec]") {
	DuckDB db(nullptr);
	Connection con(db);
	REQUIRE_NO_FAIL(con.Query("CREATE TABLE t AS SELECT i AS a, i % 7 AS b FROM range(100) r(i)"));
	// operators without a codec
	RequireNotImplemented(con, "INSERT INTO t VALUES (1, 2)", "INSERT");
	RequireNotImplemented(con, "WITH x AS MATERIALIZED (SELECT sum(a) AS s FROM t GROUP BY b) SELECT * FROM x, x x2",
	                      "CTE");
	RequireNotImplemented(con, "SELECT * FROM t POSITIONAL JOIN (SELECT a FROM t LIMIT 4)", "POSITIONAL");
	RequireNotImplemented(con, "SELECT * FROM t USING SAMPLE 10 ROWS (reservoir, 7)", "SAMPLE");
	// a function whose result the optimizer has set
	RequireNotImplemented(con, "SELECT stats(a) FROM t", "stats");
}

TEST_CASE("Test that the physical plan codec refuses functions that are bound differently",
          "[api][physical_plan_codec]") {
	DuckDB db(nullptr);
	Connection con(db);
	REQUIRE_NO_FAIL(con.Query("CREATE TABLE t AS SELECT 15::DECIMAL(4, 0) AS d"));
	REQUIRE_NO_FAIL(con.Query("SET VARIABLE type = 42::DECIMAL(4, 0)"));
	ExtensionLoader(*db.instance, "test")
	    .RegisterFunction(ScalarFunction("type_of_variable", {LogicalType::DECIMAL(4, 0)}, LogicalType::ANY,
	                                     ScalarFunction::NopFunction, BindTypeOfVariable));
	con.context->RunFunctionInTransaction([&]() {
		auto plan = PlanQuery(*con.context, "SELECT len(l) FROM (VALUES ([1, 2]), ([3])) v(l)");
		// as if the function had another return type where the plan was created
		SelectedFunctions(*plan)[0].get().SetReturnType(LogicalType::VARCHAR);
		const auto bytes = Encode(*con.context, plan->Root());
		REQUIRE_THROWS_AS(Decode(*con.context, bytes), NotImplementedException);
		// as if the function knew the type of its result only where the plan was created
		plan = PlanQuery(*con.context, "SELECT type_of_variable(d) FROM t");
		const auto variable = Encode(*con.context, plan->Root());
		ClientConfig::GetConfig(*con.context).ResetUserVariable("type");
		REQUIRE_THROWS_AS(Decode(*con.context, variable), NotImplementedException);
		// binding a decimal rounding to tens again would widen the argument again
		plan = PlanQuery(*con.context, "SELECT round(d, -1) FROM t");
		const auto rounding = Encode(*con.context, plan->Root());
		REQUIRE_THROWS_AS(Decode(*con.context, rounding), NotImplementedException);
	});
}

TEST_CASE("Test that the physical plan codec refuses damaged plans", "[api][physical_plan_codec]") {
	DuckDB db(nullptr);
	Connection con(db);
	REQUIRE_NO_FAIL(con.Query(DISABLED_OPTIMIZERS));
	REQUIRE_NO_FAIL(con.Query("CREATE TABLE t AS SELECT i AS a, i % 7 AS b, 'v' || i AS c FROM range(1000) r(i)"));
	const vector<string> queries {
	    "SELECT b, count(*), sum(a) FROM t WHERE a > 5 GROUP BY b ORDER BY b LIMIT 3",
	    "SELECT t1.c, t2.a FROM t t1 JOIN t t2 ON t1.a = t2.b AND t1.b < t2.a",
	    "SELECT a, sum(a) OVER (PARTITION BY b ORDER BY a) FROM t UNION ALL SELECT 1, 2",
	    "SELECT * FROM t t1 ASOF JOIN t t2 ON t1.b = t2.b AND t1.a >= t2.a",
	    "SELECT * FROM t t1 JOIN t t2 ON t1.a < t2.b AND t1.b > t2.a",
	    "SELECT unnest([a, b]), v FROM t, (VALUES (1), (2)) x(v)",
	};
	for (auto &query : queries) {
		INFO(query);
		con.context->RunFunctionInTransaction([&]() {
			const auto bytes = Encode(*con.context, PlanQuery(*con.context, query)->Root());
			for (idx_t size = 0; size < bytes.size(); size++) {
				REQUIRE_THROWS(Decode(*con.context, vector<data_t>(bytes.begin(), bytes.begin() + size)));
			}
			// a damaged plan may still be a plan, but it must not break the process
			for (idx_t position = 0; position < bytes.size(); position++) {
				for (const uint8_t damage : {0x01, 0x80, 0xFF}) {
					auto damaged = bytes;
					damaged[position] ^= damage;
					try {
						Decode(*con.context, std::move(damaged))->Root().ToString();
					} catch (const std::exception &) { // NOLINT: whether there is an error depends on the position
					}
				}
			}
		});
	}
}

TEST_CASE("Test the nesting limit of the binary deserializer", "[api][physical_plan_codec]") {
	MemoryStream stream;
	BinarySerializer serializer(stream);
	std::function<void(idx_t)> write_nested = [&](idx_t depth) {
		if (depth == 0) {
			serializer.WriteProperty<int32_t>(101, "leaf", 1);
			return;
		}
		serializer.WriteObject(100, "nested", [&](Serializer &) { write_nested(depth - 1); });
	};
	serializer.Begin();
	write_nested(520);
	serializer.End();

	auto read_all = [&](BinaryDeserializer &deserializer) {
		std::function<int32_t(idx_t)> read_nested = [&](idx_t depth) {
			if (depth == 0) {
				return deserializer.ReadProperty<int32_t>(101, "leaf");
			}
			int32_t leaf = 0;
			deserializer.ReadObject(100, "nested", [&](Deserializer &) { leaf = read_nested(depth - 1); });
			return leaf;
		};
		deserializer.Begin();
		auto leaf = read_nested(520);
		deserializer.End();
		return leaf;
	};
	// there is no limit unless the reader sets one: catalogs may hold deeper expressions
	stream.Rewind();
	BinaryDeserializer unlimited(stream);
	REQUIRE(read_all(unlimited) == 1);
	// the outermost object counts as a level
	stream.Rewind();
	BinaryDeserializer exact(stream);
	exact.SetMaxNestingLevel(521);
	REQUIRE(read_all(exact) == 1);
	stream.Rewind();
	BinaryDeserializer limited(stream);
	limited.SetMaxNestingLevel(520);
	REQUIRE_THROWS_AS(read_all(limited), SerializationException);
}

TEST_CASE("Test vector nesting limit and bounded string deserialization", "[api][physical_plan_codec]") {
	SECTION("deeply nested CONSTANT_VECTOR is rejected by nesting limit") {
		// Each nested CONSTANT_VECTOR layer is field 90 (uint16_t) + VectorType::CONSTANT_VECTOR (1 byte).
		constexpr idx_t DEPTH = 10000;
		MemoryStream stream;
		for (idx_t i = 0; i < DEPTH; i++) {
			stream.Write<field_id_t>(90);
			stream.Write<uint8_t>(static_cast<uint8_t>(VectorType::CONSTANT_VECTOR));
		}
		stream.Rewind();
		BinaryDeserializer deserializer(stream);
		deserializer.SetMaxNestingLevel(128);
		Vector vec(LogicalType::INTEGER, 1);
		REQUIRE_THROWS_AS(vec.Deserialize(deserializer, 1), SerializationException);
	}

	SECTION("deeply nested DICTIONARY_VECTOR is rejected by nesting limit") {
		constexpr idx_t DEPTH = 256;
		MemoryStream stream;
		BinarySerializer serializer(stream);
		for (idx_t i = 0; i < DEPTH; i++) {
			sel_t sel = 0;
			serializer.WriteProperty(90, "vector_type", VectorType::DICTIONARY_VECTOR);
			serializer.WriteProperty(91, "sel_vector", reinterpret_cast<const_data_ptr_t>(&sel), sizeof(sel_t));
			serializer.WriteProperty<idx_t>(92, "dict_count", 1);
		}
		stream.Rewind();
		BinaryDeserializer deserializer(stream);
		deserializer.SetMaxNestingLevel(64);
		Vector vec(LogicalType::INTEGER, 1);
		REQUIRE_THROWS_AS(vec.Deserialize(deserializer, 1), SerializationException);
	}

	SECTION("dictionary vector with dict_count exceeding count is rejected") {
		MemoryStream stream;
		BinarySerializer serializer(stream);
		serializer.WriteProperty(90, "vector_type", VectorType::DICTIONARY_VECTOR);
		serializer.WriteProperty(91, "sel_vector", static_cast<const_data_ptr_t>(nullptr), 0);
		serializer.WriteProperty<idx_t>(92, "dict_count", 1000000);
		stream.Rewind();
		BinaryDeserializer deserializer(stream);
		Vector vec(LogicalType::INTEGER, 1);
		REQUIRE_THROWS_AS(vec.Deserialize(deserializer, 0), SerializationException);
	}

	SECTION("truncated huge string length fails without reading past stream") {
		MemoryStream stream;
		// Object start, property 100, varint length = 0xFFFFFFFF (4 GiB - 1), only 4 bytes follow.
		stream.Write<field_id_t>(100);
		const uint8_t varint_4gib[5] = {0xFF, 0xFF, 0xFF, 0xFF, 0x0F};
		stream.WriteData(varint_4gib, sizeof(varint_4gib));
		const data_t tail[4] = {'a', 'b', 'c', 'd'};
		stream.WriteData(tail, sizeof(tail));
		const auto written = stream.GetPosition();
		// Use a non-owning stream restricted to the exact bytes written.
		MemoryStream exact_stream(stream.GetData(), written);
		BinaryDeserializer deserializer(exact_stream);
		deserializer.Begin();
		REQUIRE_THROWS_AS(deserializer.ReadProperty<string>(100, "s"), SerializationException);
	}

	SECTION("truncated huge VARCHAR byte_data_length fails before allocating") {
		MemoryStream stream;
		BinarySerializer serializer(stream);
		serializer.WriteProperty(100, "has_validity_mask", false);
		serializer.WriteProperty<optional_idx>(107, "byte_data_length", optional_idx(idx_t(1ULL << 32)));
		uint32_t len = 1;
		serializer.WriteProperty(108, "length_data", reinterpret_cast<const_data_ptr_t>(&len), sizeof(len));
		const auto written = stream.GetPosition();

		MemoryStream exact_stream(stream.GetData(), written);
		BinaryDeserializer deserializer(exact_stream);
		Vector vec(LogicalType::VARCHAR, 1);
		REQUIRE_THROWS_AS(vec.Deserialize(deserializer, 1), SerializationException);
	}

	SECTION("large valid string over 64 KiB round-trips intact") {
		const string large(200000, 'z');
		MemoryStream stream;
		BinarySerializer serializer(stream);
		serializer.Begin();
		serializer.WriteProperty(100, "s", large);
		serializer.End();
		stream.Rewind();

		BinaryDeserializer deserializer(stream);
		deserializer.Begin();
		const auto restored = deserializer.ReadProperty<string>(100, "s");
		deserializer.End();
		REQUIRE(restored == large);
	}
}

TEST_CASE("Test that the physical plan codec validates perfect hash aggregate required_bits",
          "[api][physical_plan_codec]") {
	DuckDB db(nullptr);
	Connection con(db);
	REQUIRE_NO_FAIL(con.Query("CREATE TABLE t AS SELECT (i % 4)::TINYINT AS g, i AS v FROM range(100) r(i)"));
	con.context->RunFunctionInTransaction([&]() {
		auto plan = PlanQuery(*con.context, "SELECT g, sum(v) FROM t GROUP BY g");
		// Find PhysicalPerfectHashAggregate in the plan and tamper with its required_bits before encoding.
		optional_ptr<PhysicalOperator> op = &plan->Root();
		while (op && op->type != PhysicalOperatorType::PERFECT_HASH_GROUP_BY) {
			op = op->children.empty() ? nullptr : &op->children[0].get();
		}
		REQUIRE(op != nullptr);
		auto &perfect = op->Cast<PhysicalPerfectHashAggregate>();
		REQUIRE(perfect.required_bits.size() == 1);

		const auto saved = perfect.required_bits;
		for (const idx_t bad_bits : {idx_t(0), idx_t(33), idx_t(64), idx_t(1000)}) {
			perfect.required_bits = {bad_bits};
			const auto bytes = Encode(*con.context, plan->Root());
			REQUIRE_THROWS_AS(Decode(*con.context, bytes), SerializationException);
		}
		perfect.required_bits = saved;
		REQUIRE_NOTHROW(Decode(*con.context, Encode(*con.context, plan->Root())));
	});
}

TEST_CASE("Test that the physical plan codec validates aggregate group column indices", "[api][physical_plan_codec]") {
	DuckDB db(nullptr);
	Connection con(db);
	REQUIRE_NO_FAIL(
	    con.Query("CREATE TABLE t AS SELECT 'g' || i AS s, (i % 4)::TINYINT AS k, i AS v FROM range(100) r(i)"));
	con.context->RunFunctionInTransaction([&]() {
		auto hash_plan = PlanQuery(*con.context, "SELECT s, sum(v) FROM t GROUP BY s");
		auto hashes = FindOperators<PhysicalHashAggregate>(hash_plan->Root());
		REQUIRE(hashes.size() == 1);
		auto &hash_ref = hashes[0].get().grouped_aggregate_data.groups[0]->Cast<BoundReferenceExpression>();
		const auto saved_hash = hash_ref.Index();
		for (const idx_t bad_idx : {idx_t(100), idx_t(1ULL << 28), NumericLimits<idx_t>::Maximum()}) {
			hash_ref.IndexMutable() = bad_idx;
			const auto bytes = Encode(*con.context, hash_plan->Root());
			REQUIRE_THROWS_AS(Decode(*con.context, bytes), SerializationException);
		}
		hash_ref.IndexMutable() = saved_hash;
		REQUIRE_NOTHROW(Decode(*con.context, Encode(*con.context, hash_plan->Root())));

		auto perfect_plan = PlanQuery(*con.context, "SELECT k, sum(v) FROM t GROUP BY k");
		auto perfects = FindOperators<PhysicalPerfectHashAggregate>(perfect_plan->Root());
		REQUIRE(perfects.size() == 1);
		auto &perfect_ref = perfects[0].get().groups[0]->Cast<BoundReferenceExpression>();
		const auto saved_perfect = perfect_ref.Index();
		for (const idx_t bad_idx : {idx_t(100), idx_t(1ULL << 28), NumericLimits<idx_t>::Maximum()}) {
			perfect_ref.IndexMutable() = bad_idx;
			const auto bytes = Encode(*con.context, perfect_plan->Root());
			REQUIRE_THROWS_AS(Decode(*con.context, bytes), SerializationException);
		}
		perfect_ref.IndexMutable() = saved_perfect;
		REQUIRE_NOTHROW(Decode(*con.context, Encode(*con.context, perfect_plan->Root())));
	});
}

TEST_CASE("Test that the physical plan codec validates aggregate, scan, join, and window invariants",
          "[api][physical_plan_codec]") {
	DuckDB db(nullptr);
	Connection con(db);
	REQUIRE_NO_FAIL(
	    con.Query("CREATE TABLE t AS SELECT 'g' || i AS s, (i % 4)::TINYINT AS k, i AS v FROM range(100) r(i)"));
	con.context->RunFunctionInTransaction([&]() {
		// PhysicalHashAggregate: invalid aggregate child expression, OOB child index, oversized grouping_functions.
		auto hash_plan = PlanQuery(*con.context, "SELECT s, sum(v) FROM t GROUP BY s");
		auto hashes = FindOperators<PhysicalHashAggregate>(hash_plan->Root());
		REQUIRE(hashes.size() == 1);
		auto &hash = hashes[0].get();
		auto &aggr = hash.grouped_aggregate_data.aggregates[0]->Cast<BoundAggregateExpression>();
		auto saved_child = std::move(aggr.GetChildrenMutable()[0]);
		aggr.GetChildrenMutable()[0] = make_uniq<BoundConstantExpression>(Value::BIGINT(1));
		REQUIRE_THROWS_AS(Decode(*con.context, Encode(*con.context, hash_plan->Root())), SerializationException);
		aggr.GetChildrenMutable()[0] = make_uniq<BoundReferenceExpression>(LogicalType::BIGINT, 999);
		REQUIRE_THROWS_AS(Decode(*con.context, Encode(*con.context, hash_plan->Root())), SerializationException);
		aggr.GetChildrenMutable()[0] = std::move(saved_child);

		auto saved_gf = hash.grouped_aggregate_data.grouping_functions;
		hash.grouped_aggregate_data.grouping_functions = {unsafe_vector<ProjectionIndex>(64, ProjectionIndex(0))};
		REQUIRE_THROWS_AS(Decode(*con.context, Encode(*con.context, hash_plan->Root())), SerializationException);
		hash.grouped_aggregate_data.grouping_functions = {{ProjectionIndex()}};
		REQUIRE_THROWS_AS(Decode(*con.context, Encode(*con.context, hash_plan->Root())), SerializationException);
		hash.grouped_aggregate_data.grouping_functions = std::move(saved_gf);

		auto saved_gs = hash.grouping_sets;
		hash.grouping_sets = {{ProjectionIndex()}};
		REQUIRE_THROWS_AS(Decode(*con.context, Encode(*con.context, hash_plan->Root())), SerializationException);
		hash.grouping_sets = std::move(saved_gs);
		REQUIRE_NOTHROW(Decode(*con.context, Encode(*con.context, hash_plan->Root())));

		// PhysicalPerfectHashAggregate: distinct aggregate rejected.
		auto perfect_plan = PlanQuery(*con.context, "SELECT k, sum(v) FROM t GROUP BY k");
		auto perfects = FindOperators<PhysicalPerfectHashAggregate>(perfect_plan->Root());
		REQUIRE(perfects.size() == 1);
		auto &perfect_aggr = perfects[0].get().aggregates[0]->Cast<BoundAggregateExpression>();
		perfect_aggr.GetAggregateTypeMutable() = AggregateType::DISTINCT;
		REQUIRE_THROWS_AS(Decode(*con.context, Encode(*con.context, perfect_plan->Root())), SerializationException);
		perfect_aggr.GetAggregateTypeMutable() = AggregateType::NON_DISTINCT;
		REQUIRE_NOTHROW(Decode(*con.context, Encode(*con.context, perfect_plan->Root())));

		// PhysicalUngroupedAggregate: distinct aggregate with non-BOUND_REF or OOB child rejected.
		auto ungrouped_plan = PlanQuery(*con.context, "SELECT sum(v), min(v) FROM t");
		auto ungrouped = FindOperators<PhysicalUngroupedAggregate>(ungrouped_plan->Root());
		REQUIRE(ungrouped.size() == 1);
		auto &uaggr0 = ungrouped[0].get().aggregates[0]->Cast<BoundAggregateExpression>();
		auto &uaggr1 = ungrouped[0].get().aggregates[1]->Cast<BoundAggregateExpression>();
		uaggr0.GetAggregateTypeMutable() = AggregateType::DISTINCT;
		uaggr1.GetAggregateTypeMutable() = AggregateType::DISTINCT;
		auto saved_uchild = std::move(uaggr0.GetChildrenMutable()[0]);
		uaggr0.GetChildrenMutable()[0] = make_uniq<BoundConstantExpression>(Value::BIGINT(1));
		REQUIRE_THROWS_AS(Decode(*con.context, Encode(*con.context, ungrouped_plan->Root())), SerializationException);
		uaggr0.GetChildrenMutable()[0] = make_uniq<BoundReferenceExpression>(LogicalType::BIGINT, 999);
		REQUIRE_THROWS_AS(Decode(*con.context, Encode(*con.context, ungrouped_plan->Root())), SerializationException);
		uaggr0.GetChildrenMutable()[0] = std::move(saved_uchild);
		REQUIRE_NOTHROW(Decode(*con.context, Encode(*con.context, ungrouped_plan->Root())));

		// PhysicalTableScan: OOB projection_ids, OOB column_ids, OOB table_filters index.
		auto scan_plan = PlanQuery(*con.context, "SELECT s FROM t WHERE v > 10");
		auto scans = FindOperators<PhysicalTableScan>(scan_plan->Root());
		REQUIRE(scans.size() == 1);
		auto &scan = scans[0].get();
		const auto saved_proj = scan.projection_ids;
		scan.projection_ids = {9999};
		REQUIRE_THROWS_AS(Decode(*con.context, Encode(*con.context, scan_plan->Root())), SerializationException);
		scan.projection_ids = saved_proj;

		const auto saved_cols = scan.column_ids;
		scan.column_ids[0] = ColumnIndex(9999);
		REQUIRE_THROWS_AS(Decode(*con.context, Encode(*con.context, scan_plan->Root())), SerializationException);
		scan.column_ids[0] = ColumnIndex("field");
		REQUIRE_THROWS_AS(Decode(*con.context, Encode(*con.context, scan_plan->Root())), SerializationException);
		scan.column_ids = saved_cols;

		REQUIRE(scan.table_filters != nullptr);
		auto saved_filters = std::move(scan.table_filters);
		scan.table_filters = make_uniq<TableFilterSet>();
		scan.table_filters->PushFilter(
		    ProjectionIndex(9999),
		    make_uniq<ExpressionFilter>(make_uniq<BoundConstantExpression>(Value::BOOLEAN(true))));
		REQUIRE_THROWS_AS(Decode(*con.context, Encode(*con.context, scan_plan->Root())), SerializationException);
		// Null ExpressionFilter::expr in column_filters must be rejected.
		scan.table_filters = make_uniq<TableFilterSet>();
		scan.table_filters->PushFilter(ProjectionIndex(0), make_uniq<ExpressionFilter>(nullptr));
		REQUIRE_THROWS_AS(Decode(*con.context, Encode(*con.context, scan_plan->Root())), SerializationException);
		// Out-of-range multi_column_filters index must be rejected.
		scan.table_filters = make_uniq<TableFilterSet>();
		scan.table_filters->PushMultiColumnFilter(
		    make_uniq<ExpressionFilter>(make_uniq<BoundConstantExpression>(Value::BOOLEAN(true)),
		                                vector<ProjectionIndex> {ProjectionIndex(0), ProjectionIndex(9999)}));
		REQUIRE_THROWS_AS(Decode(*con.context, Encode(*con.context, scan_plan->Root())), SerializationException);
		scan.table_filters = std::move(saved_filters);
		REQUIRE_NOTHROW(Decode(*con.context, Encode(*con.context, scan_plan->Root())));

		// PhysicalUnnest: empty select_list rejected.
		auto unnest_plan = PlanQuery(*con.context, "SELECT unnest([v, v + 1]) FROM t");
		auto unnests = FindOperators<PhysicalUnnest>(unnest_plan->Root());
		REQUIRE(unnests.size() == 1);
		auto saved_unnest = std::move(unnests[0].get().select_list);
		REQUIRE_THROWS_AS(Decode(*con.context, Encode(*con.context, unnest_plan->Root())), SerializationException);
		unnests[0].get().select_list = std::move(saved_unnest);

		// PhysicalBlockwiseNLJoin: MARK and SINGLE rejected.
		auto bnl_plan = PlanQuery(*con.context, "SELECT a.v FROM t a JOIN t b ON a.v + b.v > 50");
		auto bnls = FindOperators<PhysicalBlockwiseNLJoin>(bnl_plan->Root());
		REQUIRE(bnls.size() == 1);
		const auto saved_join_type = bnls[0].get().join_type;
		for (const auto bad_type : {JoinType::MARK, JoinType::SINGLE}) {
			bnls[0].get().join_type = bad_type;
			REQUIRE_THROWS_AS(Decode(*con.context, Encode(*con.context, bnl_plan->Root())), SerializationException);
		}
		bnls[0].get().join_type = saved_join_type;

		// PhysicalWindow: empty select_list rejected.
		auto win_plan = PlanQuery(*con.context, "SELECT sum(v) OVER (PARTITION BY k ORDER BY v) FROM t");
		auto wins = FindOperators<PhysicalWindow>(win_plan->Root());
		REQUIRE(wins.size() == 1);
		auto saved_win = std::move(wins[0].get().select_list);
		REQUIRE_THROWS_AS(Decode(*con.context, Encode(*con.context, win_plan->Root())), SerializationException);
		wins[0].get().select_list = std::move(saved_win);
	});

	// Valid 63-argument GROUPING(...) must survive physical plan codec round-trip (only >= 64 is invalid).
	REQUIRE_NO_FAIL(con.Query("CREATE TABLE t1 AS SELECT 0 AS a"));
	string args;
	for (idx_t i = 0; i < 63; i++) {
		if (i > 0) {
			args += ", ";
		}
		args += "a";
	}
	const auto grouping_query =
	    "SELECT GROUPING(" + args + ") AS g FROM t1 GROUP BY GROUPING SETS ((a), ()) ORDER BY g";
	con.context->RunFunctionInTransaction([&]() {
		auto plan = PlanQuery(*con.context, grouping_query);
		REQUIRE(FindOperators<PhysicalHashAggregate>(plan->Root()).size() == 1);
		auto restored = Decode(*con.context, Encode(*con.context, plan->Root()));
		REQUIRE(FindOperators<PhysicalHashAggregate>(restored->Root()).size() == 1);
	});
	REQUIRE_NO_FAIL(con.Query("SET debug_verify_physical_plan_codec = true"));
	auto grouping63 = con.Query(grouping_query);
	REQUIRE_NO_FAIL(*grouping63);
	REQUIRE(CHECK_COLUMN(grouping63, 0, {0, NumericLimits<int64_t>::Maximum()}));
}

TEST_CASE("Test that single-file and pruned Hive Parquet strlen pushdown survives path canonicalization",
          "[api][physical_plan_codec]") {
	struct CanonicalizeState : public OptimizerExtensionInfo {
		bool enabled = false;
		idx_t rewritten_scans = 0;

		static void Rewrite(CanonicalizeState &state, unique_ptr<LogicalOperator> &op) {
			if (state.enabled && op->type == LogicalOperatorType::LOGICAL_GET) {
				auto &get = op->Cast<LogicalGet>();
				if (auto *bind_data = dynamic_cast<MultiFileBindData *>(get.bind_data.get())) {
					auto files = bind_data->file_list->GetAllFiles();
					if (files.size() == 1) {
						const auto abs = std::filesystem::absolute(files[0].path).string();
						REQUIRE(abs != files[0].path);
						files[0].path = abs;
						bind_data->file_list = make_shared_ptr<SimpleMultiFileList>(std::move(files));
						bind_data->initial_reader.reset();
						state.rewritten_scans++;
					}
				}
			}
			for (auto &child : op->children) {
				Rewrite(state, child);
			}
		}

		static void Optimize(OptimizerExtensionInput &input, unique_ptr<LogicalOperator> &plan) {
			Rewrite(static_cast<CanonicalizeState &>(*input.info), plan);
		}
	};

	DuckDB db(nullptr);
	auto state = make_shared_ptr<CanonicalizeState>();
	OptimizerExtension ext;
	ext.optimizer_info = state;
	ext.optimize_function = CanonicalizeState::Optimize;
	OptimizerExtension::Register(DBConfig::GetConfig(*db.instance), std::move(ext));

	Connection con(db);
	const auto rel_path = TestCreatePath("codec_strlen_rel.parquet");
	REQUIRE_NO_FAIL(con.Query("COPY (SELECT (10000 + i)::VARCHAR AS s FROM range(4096) r(i)) TO '" + rel_path +
	                          "' (ROW_GROUP_SIZE 2048)"));
	const auto hive_dir = TestCreatePath("codec_strlen_hive");
	REQUIRE_NO_FAIL(
	    con.Query("COPY (SELECT (i % 2)::BIGINT AS k, (10000 + i)::VARCHAR AS s FROM range(8192) r(i)) TO '" +
	              hive_dir + "' (FORMAT PARQUET, PARTITION_BY (k), ROW_GROUP_SIZE 2048)"));

	REQUIRE_NO_FAIL(con.Query("SET debug_verify_physical_plan_codec = true"));
	state->enabled = true;

	auto res_single = con.Query("SELECT sum(strlen(s)) FROM '" + rel_path + "'");
	REQUIRE_NO_FAIL(*res_single);
	REQUIRE(CHECK_COLUMN(res_single, 0, {20480}));

	auto res_hive = con.Query("SELECT sum(strlen(s)) FROM read_parquet('" + hive_dir +
	                          "/**/*.parquet', hive_partitioning = true) WHERE k = 0");
	REQUIRE_NO_FAIL(*res_hive);
	REQUIRE(CHECK_COLUMN(res_hive, 0, {20480}));
	REQUIRE(state->rewritten_scans == 2);
}
