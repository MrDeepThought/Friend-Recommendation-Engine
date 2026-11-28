"""Request and response models of the API. Their examples fill in the Swagger page."""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_K = 100
MAX_PAIRS = 1000
Bucket = Literal["warm", "lowdeg", "cold"]
Role = Literal["center", "followee", "follower", "mutual", "hop2"]
Strategy = Literal["model", "popularity_fallback"]

_MODEL = Field(
    default=None,
    description="A loaded model's run_id or name (see GET /models); the first one if omitted.",
)


class Health(BaseModel):
    """The server and its default model."""

    status: Literal["ok"] = "ok"
    run_id: str
    model: str = Field(description="Name of the default model")
    n_nodes: int
    n_edges: int
    loaded_at: str


class ModelInfo(BaseModel):
    """The manifest of a loaded serving bundle, with its recorded metrics."""

    model_config = ConfigDict(extra="allow", protected_namespaces=())

    run_id: str
    name: str
    model: str
    classifier: str
    use_heuristics: bool
    dataset: str
    n_nodes: int
    n_edges: int
    metrics: dict[str, float] = Field(
        description="Validation and test results recorded when the model was trained"
    )


class RandomNode(BaseModel):
    node_id: int
    bucket: Bucket


class NodeSummary(BaseModel):
    """A node of the serving graph."""

    node_id: int
    in_degree: int = Field(description="Followers")
    out_degree: int = Field(description="Followees")
    pagerank: float
    is_isolated: bool = Field(description="No edge at all: only popular accounts can be offered")


class EgoNode(BaseModel):
    node_id: int
    role: Role


class EgoEdge(BaseModel):
    source: int = Field(description="The follower")
    target: int = Field(description="The followed account")


class EgoResponse(BaseModel):
    center: int
    nodes: list[EgoNode]
    edges: list[EgoEdge]
    truncated: bool = Field(description="A limit left nodes or edges out")


class PredictRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [{"node_id": 1, "k": 10, "exclude_existing": True, "explain": True}]
        },
    )

    node_id: int = Field(description="Raw node ID (see GET /nodes/random)")
    k: int = Field(default=10, ge=1, le=MAX_K, description="Recommendations wanted")
    exclude_existing: bool = Field(
        default=True, description="Leave out accounts the node already follows"
    )
    explain: bool = Field(default=True, description="Describe each pair in `reasons`")
    model: str | None = _MODEL


class ReasonsModel(BaseModel):
    """What connects the node and a recommended account in the graph.

    These describe the pair. They are **not** attributions of the model's score.
    """

    common_followees: int = Field(description="Accounts both follow")
    common_followers: int = Field(description="Accounts that follow both")
    n_paths_2: int = Field(description="Accounts the node follows that follow the candidate")
    adamic_adar: float = Field(description="Common followees, rare ones weighted more")
    follows_back: bool = Field(description="The candidate already follows the node")
    shortest_path: int | None = Field(
        description="Follow steps from the node to the candidate; null if none within the limit"
    )


class RecommendationModel(BaseModel):
    rank: int
    node_id: int
    score: float | None = Field(
        description="Model output, higher is better, comparable only within one model; "
        "null for a popularity fallback"
    )
    candidate_sources: list[str] = Field(description="Which of 2hop, ann, popular proposed it")
    reasons: ReasonsModel | None


class PredictResponse(BaseModel):
    node_id: int
    model: str
    run_id: str
    strategy: Strategy = Field(
        description="popularity_fallback: the node has no edge, so these are the most-followed "
        "accounts, not model predictions"
    )
    latency_ms: float
    recommendations: list[RecommendationModel]


NodePair = Annotated[list[int], Field(min_length=2, max_length=2)]


class ScorePairsRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid", json_schema_extra={"examples": [{"pairs": [[1, 2], [2, 1]]}]}
    )

    pairs: list[NodePair] = Field(
        min_length=1, max_length=MAX_PAIRS, description="[source, destination] raw node IDs"
    )
    model: str | None = _MODEL


class ScorePairsResponse(BaseModel):
    scores: list[float]
    run_id: str


class ErrorResponse(BaseModel):
    detail: Any
