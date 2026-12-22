//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/optimizer/join_order/join_order_search.hpp
//
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/optimizer/join_order/plan_enumerator.hpp"

namespace duckdb {

//! Searches for the join orders of one plan with a cost of its own. DuckDB still finds out which relations can be
//! reordered and how, estimates their cardinalities and builds the plan.
class JoinOrderSearch {
public:
	virtual ~JoinOrderSearch() = default;

	//! Called for every group of relations in the plan that can be reordered. The arguments outlive the enumerator.
	virtual unique_ptr<PlanEnumerator> CreateEnumerator(QueryGraphManager &query_graph_manager, CostModel &cost_model,
	                                                    const QueryGraphEdges &query_graph) = 0;
};

} // namespace duckdb
