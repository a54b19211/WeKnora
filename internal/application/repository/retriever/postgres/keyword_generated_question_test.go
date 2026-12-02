package postgres

import (
	"context"
	"fmt"
	"regexp"
	"strings"
	"testing"

	"github.com/DATA-DOG/go-sqlmock"
	"github.com/Tencent/WeKnora/internal/types"
	"github.com/stretchr/testify/require"
	gormpostgres "gorm.io/driver/postgres"
	"gorm.io/gorm"
	"gorm.io/gorm/logger"
)

// keywordSQLShape is the BM25 statement that pg_search 0.25 accepts: no
// substr/length predicate after the ||| match.
var keywordSQLShape = regexp.MustCompile(`^SELECT paradedb\.score\(id\) as score,.*FROM "embeddings" ` +
	`WHERE "knowledge_base_id" IN \(\$1,\$2\) AND content \|\|\| \$3 ` +
	`AND \(\(is_enabled IS NULL OR is_enabled = \$4\)\) ORDER BY "score" DESC LIMIT \$5$`)

// newShapeCheckedRepository fails any keyword query that still carries the
// generated-question predicate.
func newShapeCheckedRepository(t *testing.T) (*pgRepository, sqlmock.Sqlmock) {
	t.Helper()
	matcher := sqlmock.QueryMatcherFunc(func(expected, actual string) error {
		if actual == keywordScoreFunctionSQL {
			if expected != regexp.QuoteMeta(keywordScoreFunctionSQL) {
				return fmt.Errorf("unexpected score probe")
			}
			return nil
		}
		if strings.Contains(actual, "substr") || strings.Contains(actual, "length(") {
			return fmt.Errorf("keyword SQL still filters generated questions: %s", actual)
		}
		if !keywordSQLShape.MatchString(actual) {
			return fmt.Errorf("keyword SQL shape changed: %s", actual)
		}
		return nil
	})
	db, mock, err := sqlmock.New(sqlmock.QueryMatcherOption(matcher))
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, mock.ExpectationsWereMet()); _ = db.Close() })
	gdb, err := gorm.Open(gormpostgres.New(gormpostgres.Config{Conn: db}), &gorm.Config{
		DisableAutomaticPing: true,
		Logger:               logger.Default.LogMode(logger.Silent),
	})
	require.NoError(t, err)
	mock.ExpectQuery(regexp.QuoteMeta(keywordScoreFunctionSQL)).
		WillReturnRows(sqlmock.NewRows([]string{"score_function"}).AddRow("paradedb.score"))
	return NewPostgresRetrieveEngineRepository(gdb).(*pgRepository), mock
}

type kwRow struct {
	kb, chunk, source string
	sourceType        types.SourceType
}

func body(kb, chunk string) kwRow { return kwRow{kb, chunk, chunk, types.ChunkSourceType} }
func question(kb, chunk, q string) kwRow {
	return kwRow{kb, chunk, chunk + "-" + q, types.ChunkSourceType}
}

func keywordRows(rows ...kwRow) *sqlmock.Rows {
	out := sqlmock.NewRows([]string{"score", "id", "content", "source_id", "source_type",
		"chunk_id", "knowledge_id", "knowledge_base_id", "tag_id"})
	for i, r := range rows {
		out.AddRow(float64(100-i), i+1, "CTR20240001", r.source, int(r.sourceType),
			r.chunk, "doc", r.kb, "")
	}
	return out
}

func keywordParams(topK int, exclude ...string) types.RetrieveParams {
	return types.RetrieveParams{
		RetrieverType: types.KeywordsRetrieverType, Query: "CTR20240001", TopK: topK,
		KnowledgeBaseIDs:              []string{"kb-off", "kb-faq"},
		ExcludeGeneratedQuestionKBIDs: exclude,
	}
}

func resultSources(t *testing.T, results []*types.RetrieveResult) []string {
	t.Helper()
	require.Len(t, results, 1)
	ids := make([]string, 0, len(results[0].Results))
	for _, r := range results[0].Results {
		ids = append(ids, r.SourceID)
	}
	return ids
}

// Question rows of an excluded base are dropped in Go; FAQ similar questions
// (same source-id shape, base not excluded), chunk bodies and non-chunk rows stay.
func TestKeywordsRetrieveDropsGeneratedQuestionsInGo(t *testing.T) {
	repo, mock := newShapeCheckedRepository(t)
	mock.ExpectQuery("keyword").
		WithArgs("kb-off", "kb-faq", "CTR20240001", true, 33). // TopK 3 -> 3+30
		WillReturnRows(keywordRows(
			question("kb-off", "c1", "q1"),
			body("kb-off", "c1"),
			question("kb-faq", "f1", "sim1"),
			kwRow{"kb-off", "c2", "c2-x", types.SourceType(1)}, // not a chunk-sourced row
			question("kb-off", "c3", "q2"),
			body("kb-off", "c3"),
		))
	results, err := repo.KeywordsRetrieve(context.Background(), keywordParams(3, "kb-off"))
	require.NoError(t, err)
	require.Equal(t, []string{"c1", "f1-sim1", "c2-x"}, resultSources(t, results))
}

// When a full first page is mostly question rows, one larger fetch tops the
// result back up to TopK.
func TestKeywordsRetrieveRefetchesUntilTopK(t *testing.T) {
	repo, mock := newShapeCheckedRepository(t)
	first := []kwRow{body("kb-off", "c0")}
	for i := 1; i < 32; i++ { // TopK 2 -> LIMIT 32, all but one are questions
		first = append(first, question("kb-off", "c0", fmt.Sprintf("q%d", i)))
	}
	mock.ExpectQuery("keyword").WithArgs("kb-off", "kb-faq", "CTR20240001", true, 32).
		WillReturnRows(keywordRows(first...))
	second := append(append([]kwRow{}, first...), body("kb-off", "c1"), body("kb-off", "c2"))
	mock.ExpectQuery("keyword").WithArgs("kb-off", "kb-faq", "CTR20240001", true, 128).
		WillReturnRows(keywordRows(second...))
	results, err := repo.KeywordsRetrieve(context.Background(), keywordParams(2, "kb-off"))
	require.NoError(t, err)
	require.Equal(t, []string{"c0", "c1"}, resultSources(t, results))
}

// A short page means the index has nothing more: no second query.
func TestKeywordsRetrieveNoRefetchWhenIndexExhausted(t *testing.T) {
	repo, mock := newShapeCheckedRepository(t)
	mock.ExpectQuery("keyword").WithArgs("kb-off", "kb-faq", "CTR20240001", true, 40).
		WillReturnRows(keywordRows(question("kb-off", "c1", "q1"), body("kb-off", "c1")))
	results, err := repo.KeywordsRetrieve(context.Background(), keywordParams(10, "kb-off"))
	require.NoError(t, err)
	require.Equal(t, []string{"c1"}, resultSources(t, results))
}

// Question generation on (nothing excluded): same SQL shape, LIMIT = TopK,
// question rows are kept, one query only — the pre-change behaviour.
func TestKeywordsRetrieveQuestionGenerationOnUnchanged(t *testing.T) {
	repo, mock := newShapeCheckedRepository(t)
	mock.ExpectQuery("keyword").WithArgs("kb-off", "kb-faq", "CTR20240001", true, 3).
		WillReturnRows(keywordRows(
			question("kb-off", "c1", "q1"),
			body("kb-off", "c1"),
			question("kb-faq", "f1", "sim1"),
		))
	results, err := repo.KeywordsRetrieve(context.Background(), keywordParams(3))
	require.NoError(t, err)
	require.Equal(t, []string{"c1-q1", "c1", "f1-sim1"}, resultSources(t, results))
}

func TestKeywordFetchLimit(t *testing.T) {
	require.Equal(t, 5, keywordFetchLimit(5, false))
	require.Equal(t, 35, keywordFetchLimit(5, true))
	require.Equal(t, 300, keywordFetchLimit(100, true))
	require.Equal(t, 0, keywordFetchLimit(0, true))
}
