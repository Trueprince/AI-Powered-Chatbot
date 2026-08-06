import os

import numpy as np
import pytest
from docx import Document

import core


class FakeModel:
    """Deterministic stand-in for SentenceTransformer."""

    def __init__(self, dim=core.EMBEDDING_DIM):
        self.dim = dim
        self.calls = []

    def encode(self, texts, show_progress_bar=False):
        self.calls.append(list(texts))
        vectors = []
        for text in texts:
            vec = np.zeros(self.dim, dtype="float32")
            vec[len(text) % self.dim] = 1.0
            vec[0] += 0.5
            vectors.append(vec)
        return np.array(vectors)


def make_txt(path, text):
    path.write_text(text, encoding="utf-8")
    return str(path)


class TestNormalize:
    def test_returns_unit_vectors_as_float32(self):
        out = core.normalize([[3.0, 4.0], [1.0, 0.0]])
        assert out.dtype == np.float32
        np.testing.assert_allclose(out[0], [0.6, 0.8], atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(out, axis=1), [1.0, 1.0], atol=1e-6)

    def test_zero_vector_is_left_untouched(self):
        np.testing.assert_array_equal(core.normalize([[0.0, 0.0]]), [[0.0, 0.0]])


class TestLoadOther:
    def test_reads_txt_as_single_page(self, tmp_path):
        path = make_txt(tmp_path / "a.txt", "hello world")
        assert core.load_other(path) == [{"page": 1, "text": "hello world"}]

    def test_reads_docx_paragraphs_joined_by_newline(self, tmp_path):
        doc = Document()
        doc.add_paragraph("first")
        doc.add_paragraph("second")
        path = tmp_path / "a.docx"
        doc.save(str(path))
        assert core.load_other(str(path)) == [{"page": 1, "text": "first\nsecond"}]

    def test_extension_matching_is_case_insensitive(self, tmp_path):
        path = make_txt(tmp_path / "a.TXT", "shout")
        assert core.load_other(path)[0]["text"] == "shout"

    def test_unsupported_extension_returns_empty(self, tmp_path):
        path = make_txt(tmp_path / "a.md", "ignored")
        assert core.load_other(path) == []


class TestLoadPdf:
    def test_keeps_page_numbers_and_skips_empty_pages(self, monkeypatch):
        class Page:
            def __init__(self, text):
                self._text = text

            def extract_text(self):
                return self._text

        class Reader:
            def __init__(self, path):
                self.pages = [Page("one"), Page(""), Page(None), Page("four")]

        monkeypatch.setattr(core, "PdfReader", Reader)
        assert core.load_pdf("whatever.pdf") == [
            {"page": 1, "text": "one"},
            {"page": 4, "text": "four"},
        ]


class TestChunkPages:
    def test_splits_on_word_boundaries_and_keeps_page(self):
        pages = [{"page": 7, "text": "a b c d e"}]
        assert core.chunk_pages(pages, chunk_size=2) == [
            {"text": "a b", "page": 7},
            {"text": "c d", "page": 7},
            {"text": "e", "page": 7},
        ]

    def test_whitespace_only_pages_produce_no_chunks(self):
        assert core.chunk_pages([{"page": 1, "text": "   \n\t "}]) == []

    def test_default_chunk_size_keeps_short_page_intact(self):
        text = " ".join(str(i) for i in range(300))
        chunks = core.chunk_pages([{"page": 1, "text": text}])
        assert len(chunks) == 2
        assert len(chunks[0]["text"].split()) == 250


class TestLoadAllDocuments:
    def test_tags_folder_and_source_and_skips_unsupported(self, tmp_path):
        make_txt(tmp_path / "root.txt", "root text")
        make_txt(tmp_path / "notes.md", "skipped")
        (tmp_path / "HR").mkdir()
        make_txt(tmp_path / "HR" / "policy.txt", "leave policy")
        (tmp_path / "HR" / "nested").mkdir()
        make_txt(tmp_path / "HR" / "nested" / "deep.txt", "deep text")

        chunks = core.load_all_documents(str(tmp_path))
        by_source = {c["source"]: c for c in chunks}

        assert set(by_source) == {"root.txt", "policy.txt", "deep.txt"}
        assert by_source["root.txt"]["folder"] == ""
        assert by_source["policy.txt"]["folder"] == "HR"
        assert by_source["deep.txt"]["folder"] == "HR"

    def test_pdf_files_are_parsed_and_chunked(self, tmp_path, monkeypatch):
        (tmp_path / "finance").mkdir()
        (tmp_path / "finance" / "budget.pdf").write_bytes(b"%PDF-fake")
        monkeypatch.setattr(
            core, "load_pdf", lambda path: [{"page": 2, "text": "revenue up"}]
        )
        assert core.load_all_documents(str(tmp_path)) == [
            {
                "text": "revenue up",
                "page": 2,
                "source": "budget.pdf",
                "folder": "finance",
            }
        ]

    def test_empty_directory_yields_no_chunks(self, tmp_path):
        assert core.load_all_documents(str(tmp_path)) == []


class TestBuildIndex:
    def test_builds_index_and_parallel_doc_store(self, tmp_path):
        make_txt(tmp_path / "a.txt", "alpha beta")
        (tmp_path / "HR").mkdir()
        make_txt(tmp_path / "HR" / "b.txt", "gamma")

        model = FakeModel()
        index, doc_store = core.build_index(model, str(tmp_path))

        assert index.ntotal == len(doc_store) == 2
        assert {d["source"] for d in doc_store} == {"a.txt", "b.txt"}
        assert set(doc_store[0]) == {"text", "source", "page", "folder"}
        assert model.calls == [[d["text"] for d in doc_store]]

    def test_raises_when_no_documents(self, tmp_path):
        with pytest.raises(ValueError, match="No documents found"):
            core.build_index(FakeModel(), str(tmp_path))


class TestSearch:
    @staticmethod
    def store(*folders):
        return [
            {"text": f"text {i}", "source": f"f{i}.txt", "page": i + 1, "folder": folder}
            for i, folder in enumerate(folders)
        ]

    class FakeIndex:
        def __init__(self, indices):
            self.indices = indices
            self.requested_k = None

        def search(self, vectors, k):
            self.requested_k = k
            return np.zeros((1, len(self.indices))), np.array([self.indices])

    def test_returns_text_and_metadata_pairs_limited_to_top_k(self):
        index = self.FakeIndex([0, 1, 2])
        results = core.search(FakeModel(), index, self.store("HR", "HR", "HR"), "q", top_k=2)
        assert [text for text, _ in results] == ["text 0", "text 1"]
        assert results[0][1]["source"] == "f0.txt"
        assert index.requested_k == 6

    def test_skips_padding_indices(self):
        index = self.FakeIndex([-1, 1])
        results = core.search(FakeModel(), index, self.store("HR", "HR"), "q")
        assert [meta["page"] for _, meta in results] == [2]

    def test_folder_filter_excludes_other_folders(self):
        index = self.FakeIndex([0, 1, 2])
        store = self.store("HR", "finance", "HR")
        results = core.search(FakeModel(), index, store, "q", folder_filter="finance")
        assert [meta["source"] for _, meta in results] == ["f1.txt"]

    def test_all_filter_keeps_every_folder(self):
        index = self.FakeIndex([0, 1])
        results = core.search(FakeModel(), index, self.store("HR", "finance"), "q")
        assert len(results) == 2


class TestBuildLlmPayload:
    results = [
        ("leave text", {"source": "hr.pdf", "page": 3, "folder": "HR"}),
        ("budget text", {"source": "fin.pdf", "page": 9, "folder": "finance"}),
    ]

    def test_context_contains_every_source_page_and_text(self):
        payload = core.build_llm_payload("Q?", self.results, "All")
        user = payload["messages"][1]["content"]
        assert "[hr.pdf] Page: 3\nleave text" in user
        assert "[fin.pdf] Page: 9\nbudget text" in user
        assert user.endswith("QUESTION:\nQ?")

    def test_scope_is_restricted_for_a_single_folder(self):
        system = core.build_llm_payload("Q?", self.results, "HR")["messages"][0]["content"]
        assert "Answer from 'HR' knowledge base only." in system

    def test_scope_is_global_for_all(self):
        system = core.build_llm_payload("Q?", self.results, "All")["messages"][0]["content"]
        assert "Answer using all available knowledge bases." in system

    def test_model_and_temperature_are_pinned(self):
        payload = core.build_llm_payload("Q?", [], "All")
        assert payload["model"] == "mistral-large-latest"
        assert payload["temperature"] == 0.2


class TestAskLlm:
    class FakeResponse:
        def __init__(self, payload, error=None):
            self._payload = payload
            self._error = error

        def raise_for_status(self):
            if self._error:
                raise self._error

        def json(self):
            return self._payload

    def test_posts_authorized_request_and_returns_answer(self, monkeypatch):
        captured = {}

        def fake_post(url, headers=None, json=None, timeout=None):
            captured.update(url=url, headers=headers, json=json, timeout=timeout)
            return self.FakeResponse(
                {"choices": [{"message": {"content": "the answer"}}]}
            )

        monkeypatch.setattr(core.requests, "post", fake_post)
        answer = core.ask_llm("Q?", [], "All", "secret-key")

        assert answer == "the answer"
        assert captured["url"] == core.MISTRAL_URL
        assert captured["headers"]["Authorization"] == "Bearer secret-key"
        assert captured["timeout"] == 60
        assert captured["json"] == core.build_llm_payload("Q?", [], "All")

    def test_http_errors_propagate(self, monkeypatch):
        error = RuntimeError("boom")
        monkeypatch.setattr(
            core.requests,
            "post",
            lambda *a, **k: self.FakeResponse({}, error=error),
        )
        with pytest.raises(RuntimeError, match="boom"):
            core.ask_llm("Q?", [], "All", "key")


class TestGetFolders:
    def test_lists_sorted_directories_after_all(self, tmp_path):
        for name in ("policy", "HRM", "finance"):
            (tmp_path / name).mkdir()
        make_txt(tmp_path / "loose.txt", "x")
        assert core.get_folders(str(tmp_path)) == ["All"] + sorted(
            ["policy", "HRM", "finance"]
        )

    def test_only_all_when_no_subfolders(self, tmp_path):
        assert core.get_folders(str(tmp_path)) == ["All"]

    def test_missing_directory_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            core.get_folders(os.path.join(str(tmp_path), "nope"))


class TestUniqueSources:
    def test_deduplicates_by_source_and_page_keeping_first_index(self):
        results = [
            ("t1", {"source": "a.pdf", "page": 1, "folder": "HR"}),
            ("t2", {"source": "a.pdf", "page": 1, "folder": "HR"}),
            ("t3", {"source": "a.pdf", "page": 2, "folder": "HR"}),
        ]
        assert core.unique_sources(results) == [
            {"idx": 1, "source": "a.pdf", "page": 1, "folder": "HR"},
            {"idx": 3, "source": "a.pdf", "page": 2, "folder": "HR"},
        ]

    def test_missing_folder_defaults_to_empty_string(self):
        assert core.unique_sources([("t", {"source": "a.pdf", "page": 1})]) == [
            {"idx": 1, "source": "a.pdf", "page": 1, "folder": ""}
        ]

    def test_empty_results(self):
        assert core.unique_sources([]) == []
