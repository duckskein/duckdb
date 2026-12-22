#include "catch.hpp"
#include "test_helpers.hpp"

#include "duckdb/common/multi_file/multi_file_list.hpp"
#include "duckdb/common/multi_file/multi_file_states.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/optimizer/optimizer_extension.hpp"
#include "duckdb/planner/operator/logical_get.hpp"

using namespace duckdb;

namespace {

//! The files that every scan reads instead of the files that its query names, if there are any
struct ReplacedFiles : public OptimizerExtensionInfo {
	optional<vector<OpenFileInfo>> files;
	bool keep_initial_reader = false;
	bool pre_optimize = false;
};

void ReplaceFilesImpl(const ReplacedFiles &state, unique_ptr<LogicalOperator> &plan) {
	if (state.files && plan->type == LogicalOperatorType::LOGICAL_GET) {
		auto &bind_data = plan->Cast<LogicalGet>().bind_data->Cast<MultiFileBindData>();
		bind_data.file_list = make_shared_ptr<SimpleMultiFileList>(*state.files);
		if (!state.keep_initial_reader) {
			bind_data.initial_reader.reset();
			bind_data.union_readers.clear();
		}
	}
	for (auto &child : plan->children) {
		ReplaceFilesImpl(state, child);
	}
}

void ReplaceFilesPre(OptimizerExtensionInput &input, unique_ptr<LogicalOperator> &plan) {
	auto &state = static_cast<ReplacedFiles &>(*input.info);
	if (state.pre_optimize) {
		ReplaceFilesImpl(state, plan);
	}
}

void ReplaceFiles(OptimizerExtensionInput &input, unique_ptr<LogicalOperator> &plan) {
	auto &state = static_cast<ReplacedFiles &>(*input.info);
	if (!state.pre_optimize) {
		ReplaceFilesImpl(state, plan);
	}
}

OpenFileInfo FilePart(const string &path, idx_t file_index, idx_t start, idx_t end) {
	OpenFileInfo file(path);
	file.file_index = file_index;
	RowGroupRange row_groups;
	row_groups.start = start;
	row_groups.end = end;
	file.row_groups = row_groups;
	return file;
}

struct PartialScanFixture {
	PartialScanFixture() : db(nullptr), con(db), replaced(make_shared_ptr<ReplacedFiles>()) {
		OptimizerExtension extension;
		extension.pre_optimize_function = ReplaceFilesPre;
		extension.optimize_function = ReplaceFiles;
		extension.optimizer_info = replaced;
		OptimizerExtension::Register(DBConfig::GetConfig(*db.instance), std::move(extension));
		// three files of five row groups
		for (idx_t i = 0; i < 3; i++) {
			paths.push_back(TestCreatePath("partial_file_scan_" + to_string(i) + ".parquet"));
			REQUIRE_NO_FAIL(con.Query("COPY (SELECT " + to_string(i) + " * 10240 + range AS i FROM range(10240)) TO '" +
			                          paths[i] + "' (ROW_GROUP_SIZE 2048)"));
		}
	}

	unique_ptr<QueryResult> Scan(const string &query, vector<OpenFileInfo> files) {
		replaced->files = std::move(files);
		auto result = con.Query(query);
		replaced->files.reset();
		return result;
	}

	DuckDB db;
	Connection con;
	shared_ptr<ReplacedFiles> replaced;
	vector<string> paths;
};

} // namespace

TEST_CASE("Test scans of a part of the files", "[api][partial_file_scan]") {
	PartialScanFixture fixture;
	auto &paths = fixture.paths;
	const auto files = "['" + StringUtil::Join(paths, "', '") + "']";
	const auto verify = GENERATE(false, true);
	REQUIRE_NO_FAIL(fixture.con.Query("SET debug_verify_physical_plan_codec = " + string(verify ? "true" : "false")));

	OpenFileInfo whole(paths[1]);
	whole.file_index = 1;
	const vector<vector<OpenFileInfo>> parts {
	    {FilePart(paths[0], 0, 0, 5), FilePart(paths[1], 1, 0, 2)},
	    {FilePart(paths[1], 1, 2, 3)},
	    {FilePart(paths[1], 1, 3, 5), FilePart(paths[2], 2, 0, 5)},
	    {whole},
	    // nothing to read
	    {FilePart(paths[2], 2, 5, 5)},
	    {},
	};
	const vector<pair<idx_t, idx_t>> expected_rows {{0, 14336},     {14336, 16384}, {16384, 30720},
	                                                {10240, 20480}, {0, 0},         {0, 0}};
	for (idx_t i = 0; i < parts.size(); i++) {
		INFO("part " << i);
		const auto rows = "(SELECT range AS i FROM range(" + to_string(expected_rows[i].first) + ", " +
		                  to_string(expected_rows[i].second) + "))";
		// in the order of the list
		auto result = fixture.Scan("SELECT i FROM read_parquet(" + files + ")", parts[i]);
		REQUIRE_NO_FAIL(*result);
		REQUIRE(result->Equals(*fixture.con.Query("FROM " + rows)));
		// with the index and the row numbers that the files have in the whole scan
		result = fixture.Scan("SELECT count(*) AS count, sum(i) AS sum, count(*) FILTER (file_index <> i // 10240 OR "
		                      "file_row_number <> i % 10240) AS misplaced FROM read_parquet(" +
		                          files + ")",
		                      parts[i]);
		REQUIRE_NO_FAIL(*result);
		REQUIRE(result->Equals(
		    *fixture.con.Query("SELECT count(*) AS count, sum(i) AS sum, 0::BIGINT AS misplaced FROM " + rows)));
	}
	// a filter on the index skips files
	auto result = fixture.Scan("SELECT count(*) FROM read_parquet(" + files + ") WHERE file_index = 2", parts[2]);
	REQUIRE(CHECK_COLUMN(result, 0, {10240}));
}

TEST_CASE("Test that scans refuse row groups that they cannot read", "[api][partial_file_scan]") {
	PartialScanFixture fixture;
	auto &path = fixture.paths[0];
	const auto query = "SELECT * FROM '" + path + "'";
	REQUIRE_THAT(fixture.Scan(query, {FilePart(path, 0, 4, 6)})->GetError(), Catch::Contains("do not exist"));
	REQUIRE_THAT(fixture.Scan(query, {FilePart(path, 0, 3, 2)})->GetError(), Catch::Contains("do not exist"));

	const auto csv = TestCreatePath("partial_file_scan.csv");
	REQUIRE_NO_FAIL(fixture.con.Query("COPY (FROM range(10)) TO '" + csv + "'"));
	const auto database = TestCreatePath("partial_file_scan.db");
	REQUIRE_NO_FAIL(fixture.con.Query("ATTACH '" + database + "' AS part"));
	REQUIRE_NO_FAIL(fixture.con.Query("CREATE TABLE part.t AS FROM range(10)"));
	REQUIRE_NO_FAIL(fixture.con.Query("DETACH part"));
	const vector<pair<string, string>> readers {
	    {"read_csv", csv}, {"read_text", csv}, {"read_blob", csv}, {"read_duckdb", database}};
	for (const auto &reader : readers) {
		INFO(reader.first);
		const auto scan = "SELECT * FROM " + reader.first + "('" + reader.second + "')";
		REQUIRE_NO_FAIL(*fixture.con.Query(scan));
		REQUIRE_THAT(fixture.Scan(scan, {FilePart(reader.second, 0, 0, 1)})->GetError(),
		             Catch::Contains("cannot read some row groups"));
	}

	// Replacing file_list with a row_groups slice on the same path must not reuse a stale initial_reader or
	// union_reader.
	fixture.replaced->keep_initial_reader = true;
	auto partial = fixture.Scan("SELECT count(*), sum(i) FROM '" + path + "'", {FilePart(path, 0, 1, 3)});
	REQUIRE_NO_FAIL(*partial);
	REQUIRE(CHECK_COLUMN(partial, 0, {4096}));
	REQUIRE(CHECK_COLUMN(partial, 1, {16775168}));
	auto partial_union = fixture.Scan("SELECT count(*), sum(i) FROM read_parquet('" + path + "', union_by_name = true)",
	                                  {FilePart(path, 0, 1, 3)});
	REQUIRE_NO_FAIL(*partial_union);
	REQUIRE(CHECK_COLUMN(partial_union, 0, {4096}));
	REQUIRE(CHECK_COLUMN(partial_union, 1, {16775168}));
	REQUIRE_THAT(fixture.Scan("SELECT * FROM read_csv('" + csv + "')", {FilePart(csv, 0, 0, 1)})->GetError(),
	             Catch::Contains("cannot read some row groups"));
	REQUIRE_THAT(fixture.Scan("SELECT * FROM read_csv('" + csv + "', union_by_name = true)", {FilePart(csv, 0, 0, 1)})
	                 ->GetError(),
	             Catch::Contains("cannot read some row groups"));
	fixture.replaced->pre_optimize = true;
	auto partial_count = fixture.Scan("SELECT count(*) FROM '" + path + "'", {FilePart(path, 0, 1, 3)});
	REQUIRE_NO_FAIL(*partial_count);
	REQUIRE(CHECK_COLUMN(partial_count, 0, {4096}));
	// Replacing a multi-file scan's file_list with file 2 while keeping file 0's initial_reader must not use file 0's
	// min/max statistics to prune a filter matching file 2 (i >= 25000).
	const auto all_files = "['" + StringUtil::Join(fixture.paths, "', '") + "']";
	auto filtered_other = fixture.Scan("SELECT count(*), sum(i) FROM read_parquet(" + all_files + ") WHERE i >= 25000",
	                                   {FilePart(fixture.paths[2], 2, 0, 5)});
	REQUIRE_NO_FAIL(*filtered_other);
	REQUIRE(CHECK_COLUMN(filtered_other, 0, {5720}));
	REQUIRE(CHECK_COLUMN(filtered_other, 1, {159356340}));
	fixture.replaced->pre_optimize = false;
	fixture.replaced->keep_initial_reader = false;
}

TEST_CASE("Test that a user cannot set the index of a file", "[api][partial_file_scan]") {
	PartialScanFixture fixture;
	for (const string value : {"7", "'abc'"}) {
		auto result = fixture.con.Query("SELECT DISTINCT file_index FROM read_parquet([{'filename': '" +
		                                fixture.paths[0] + "', 'file_index': " + value + "}])");
		REQUIRE_NO_FAIL(*result);
		REQUIRE(CHECK_COLUMN(result, 0, {0}));
	}
}
