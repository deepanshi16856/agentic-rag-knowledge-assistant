from app.agent import NO_ANSWER, RagAgent, parse_route
from app.ingestion import ingest_pdf
from tests.fakes import ScriptedLLM


def make_agent(store, samples_dir, llm, max_distance=0.9):
    for pdf in samples_dir.glob("*.pdf"):
        ingest_pdf(pdf, store, chunk_size=400, chunk_overlap=80)
    return RagAgent(store, llm, top_k=3, max_distance=max_distance)


def test_search_route_returns_grounded_answer_with_sources(store, samples_dir):
    llm = ScriptedLLM(tool="search_documents")
    agent = make_agent(store, samples_dir, llm)
    out = agent.ask("How many days of paid annual leave do employees get?")
    assert out["route"] == "search_documents"
    assert out["answer"].startswith("Fake answer")
    assert out["sources"] and out["sources"][0]["source"] == "acme_leave_policy.pdf"
    # the answer prompt contains retrieved context and the grounding rules
    answer_call = llm.calls[-1]
    assert "<context>" in answer_call["prompt"] and "ONLY" in answer_call["system"]
    assert [s["node"] for s in out["trace"]] == ["route", "search_documents", "generate"]


def test_irrelevant_question_is_refused_without_calling_llm_to_answer(store, samples_dir):
    llm = ScriptedLLM(tool="search_documents")
    agent = make_agent(store, samples_dir, llm, max_distance=0.2)
    out = agent.ask("zzzz qqqq xxxx")
    assert out["answer"] == NO_ANSWER
    assert out["sources"] == []
    assert len(llm.calls) == 1  # only the router call, no generation


def test_list_documents_route(store, samples_dir):
    agent = make_agent(store, samples_dir, ScriptedLLM(tool="list_documents"))
    out = agent.ask("What documents do you have?")
    assert out["route"] == "list_documents"
    assert "acme_leave_policy.pdf" in out["answer"]


def test_direct_route_skips_retrieval(store, samples_dir):
    agent = make_agent(store, samples_dir, ScriptedLLM(tool="direct_answer", answer="Hi!"))
    out = agent.ask("hello")
    assert out["answer"] == "Hi!" and out["sources"] == []
    assert [s["node"] for s in out["trace"]] == ["route", "direct_answer"]


def test_router_failure_falls_back_to_search(store, samples_dir):
    class BrokenRouter(ScriptedLLM):
        def generate(self, prompt, system=None, json_mode=False):
            if json_mode:
                raise RuntimeError("boom")
            return super().generate(prompt, system, json_mode)

    agent = make_agent(store, samples_dir, BrokenRouter())
    assert agent.ask("annual leave days?")["route"] == "search_documents"


def test_parse_route_handles_garbage():
    assert parse_route("not json", "q") == ("search_documents", "q")
    assert parse_route('{"tool": "rm -rf"}', "q") == ("search_documents", "q")
    assert parse_route('{"tool": "list_documents", "query": ""}', "q") == ("list_documents", "q")
