//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/execution/physical_plan_codec.hpp
//
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/common/common.hpp"
#include "duckdb/planner/bound_parameter_map.hpp"

namespace duckdb {
class ClientContext;
class PhysicalOperator;
class PhysicalPlan;
class PreparedStatementData;
class ReadStream;
class WriteStream;

//! Encodes the operators of a physical plan, and restores them without optimizing or planning again. The functions in
//! their expressions are bound again to the arguments that they had. Execution state is not encoded.
//! The bytes are for a process with the same build: they have no version
class PhysicalPlanCodec {
public:
	//! Plans whose expressions or types nest deeper than this are refused when they are restored
	static constexpr idx_t MAX_NESTING_LEVEL = 512;

	//! Throws a NotImplementedException if an operator or a function in the plan has no codec
	static void Serialize(ClientContext &context, const PhysicalOperator &root, WriteStream &stream);
	//! Adds the operators to the plan, and returns their root. Throws a NotImplementedException if a function cannot
	//! be restored as it was. Bound parameters are restored into the entries of the parameter map
	static PhysicalOperator &Deserialize(ClientContext &context, ReadStream &stream, PhysicalPlan &plan,
	                                     bound_parameter_map_t &parameters);

	//! Replaces the physical plan of the statement with its restored copy, if all of it can be restored
	//! (debug_verify_physical_plan_codec)
	static void Verify(ClientContext &context, PreparedStatementData &statement);
};

} // namespace duckdb
