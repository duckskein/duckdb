#include "catch.hpp"
#include "test_helpers.hpp"

#include "duckdb/main/config.hpp"
#include "duckdb/optimizer/join_order/join_order_search.hpp"
#include "duckdb/optimizer/join_order/query_graph_manager.hpp"
#include "duckdb/optimizer/optimizer_extension.hpp"

using namespace duckdb;

namespace {

enum class SearchKind { NONE, NATIVE, MOST_EXPENSIVE, GIVE_UP };

struct SearchInfo : OptimizerExtensionInfo {
	SearchKind kind = SearchKind::NONE;
	//! How often a search was asked for
	idx_t plans = 0;
	//! The number of relations of each group that was ordered
	vector<idx_t> groups;
};

//! Keeps the most expensive join tree for each set of relations
class MostExpensiveEnumerator : public PlanEnumerator {
public:
	using PlanEnumerator::PlanEnumerator;

protected:
	optional_ptr<DPJoinNode> EmitPair(JoinRelationSet &left, JoinRelationSet &right,
	                                  const vector<reference<NeighborInfo>> &info) override {
		auto &set = query_graph_manager.set_manager.Union(left, right);
		auto plan = CreateJoinTree(set, info, *plans.at(left), *plans.at(right));
		if (!plan) {
			return nullptr;
		}
		auto &best = plans[set];
		if (!best || plan->cost > best->cost) {
			best = std::move(plan);
		}
		return best.get();
	}
};

class GiveUpEnumerator : public PlanEnumerator {
public:
	using PlanEnumerator::PlanEnumerator;

	bool SolveJoinOrder() override {
		return false;
	}
};

class TestSearch : public JoinOrderSearch {
public:
	explicit TestSearch(SearchInfo &info) : info(info) {
	}

	unique_ptr<PlanEnumerator> CreateEnumerator(QueryGraphManager &query_graph_manager, CostModel &cost_model,
	                                            const QueryGraphEdges &query_graph) override {
		info.groups.push_back(query_graph_manager.relation_manager.NumRelations());
		switch (info.kind) {
		case SearchKind::MOST_EXPENSIVE:
			return make_uniq<MostExpensiveEnumerator>(query_graph_manager, cost_model, query_graph);
		case SearchKind::GIVE_UP:
			return make_uniq<GiveUpEnumerator>(query_graph_manager, cost_model, query_graph);
		default:
			return make_uniq<PlanEnumerator>(query_graph_manager, cost_model, query_graph);
		}
	}

private:
	SearchInfo &info;
};

unique_ptr<JoinOrderSearch> CreateSearch(OptimizerExtensionInput &input, const LogicalOperator &) {
	auto &info = static_cast<SearchInfo &>(*input.info);
	info.plans++;
	if (info.kind == SearchKind::NONE) {
		return nullptr;
	}
	return make_uniq<TestSearch>(info);
}

shared_ptr<SearchInfo> RegisterSearch(Connection &connection, SearchKind kind) {
	auto info = make_shared_ptr<SearchInfo>();
	info->kind = kind;
	OptimizerExtension extension;
	extension.optimizer_info = info;
	extension.join_order_search = CreateSearch;
	OptimizerExtension::Register(DBConfig::GetConfig(*connection.context), std::move(extension));
	return info;
}

string Explain(Connection &connection, const string &query) {
	auto result = connection.Query("EXPLAIN " + query);
	REQUIRE_NO_FAIL(*result);
	return result->Collection().GetValue(1, 0).ToString();
}

} // namespace

TEST_CASE("An extension can search for the join orders", "[optimizer][join_order_search]") {
	DuckDB db(nullptr);
	Connection connection(db);
	REQUIRE_NO_FAIL(connection.Query("CREATE TABLE small AS SELECT i FROM range(10) t(i)"));
	REQUIRE_NO_FAIL(connection.Query("CREATE TABLE medium AS SELECT i, i % 7 AS j FROM range(1000) t(i)"));
	REQUIRE_NO_FAIL(connection.Query("CREATE TABLE large AS SELECT i % 1000 AS i, i AS v FROM range(100000) t(i)"));
	const string three_tables = "SELECT sum(v), count(*) FROM large JOIN medium USING (i) JOIN small USING (i)";
	const string native_plan = Explain(connection, three_tables);

	auto info = RegisterSearch(connection, SearchKind::NONE);
	const auto check_rows = [&]() {
		auto result = connection.Query(three_tables);
		// The rows of `large` with i < 10 are v = 1000 * n + i, for n from 0 to 99.
		REQUIRE(CHECK_COLUMN(result, 0, {49504500}));
		REQUIRE(CHECK_COLUMN(result, 1, {1000}));
	};

	SECTION("Without a search, DuckDB orders the joins") {
		REQUIRE(Explain(connection, three_tables) == native_plan);
		REQUIRE(info->plans == 1);
		REQUIRE(info->groups.empty());
		check_rows();
	}
	SECTION("DuckDB's own enumerator gives the same plan") {
		info->kind = SearchKind::NATIVE;
		REQUIRE(Explain(connection, three_tables) == native_plan);
		REQUIRE(info->groups == vector<idx_t> {3});
		check_rows();
	}
	SECTION("Another enumerator gives another plan with the same rows") {
		info->kind = SearchKind::MOST_EXPENSIVE;
		REQUIRE(Explain(connection, three_tables) != native_plan);
		check_rows();
	}
	SECTION("The joins stay as they are if the enumerator finds no order") {
		info->kind = SearchKind::GIVE_UP;
		check_rows();
	}
	SECTION("Every group of a plan has its own enumerator") {
		info->kind = SearchKind::MOST_EXPENSIVE;
		auto result =
		    connection.Query("SELECT count(*), sum(n) FROM small JOIN (SELECT large.i, count(*) AS n FROM large "
		                     "JOIN medium USING (i) JOIN small USING (i) GROUP BY large.i) USING (i)");
		REQUIRE(CHECK_COLUMN(result, 0, {10}));
		REQUIRE(CHECK_COLUMN(result, 1, {1000}));
		REQUIRE(info->plans == 1);
		std::sort(info->groups.begin(), info->groups.end());
		REQUIRE(info->groups == vector<idx_t> {2, 3});
	}
	SECTION("The first extension that returns a search is the one that is used") {
		auto second = RegisterSearch(connection, SearchKind::NATIVE);
		auto third = RegisterSearch(connection, SearchKind::MOST_EXPENSIVE);
		REQUIRE(Explain(connection, three_tables) == native_plan);
		REQUIRE(info->plans == 1);
		REQUIRE(second->groups == vector<idx_t> {3});
		REQUIRE(third->plans == 0);
	}
}
