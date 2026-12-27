from src.documents import load_document, chunk_documents
from src.storage import new_chat, save_chat, load_chat, list_chats, delete_chat
from src.pdf_export import export_chat
from src.rag import answer_question, ABSTAIN


def test_ingestion():
    docs = load_document('act.html', b'<h1>Section 1</h1><script>bad()</script><p>Public records.</p>')
    assert 'bad()' not in docs[0].page_content
    chunks = chunk_documents(docs, 100, 10)
    assert chunks[0].metadata['source'] == 'act.html'
    assert chunks[0].metadata['chunk_id'] == 1


def test_chat_storage(tmp_path):
    path = str(tmp_path / 'chats.db')
    cid = new_chat(path)
    messages = [{'role': 'user', 'content': 'Question?'}]
    save_chat(cid, messages, path)
    assert load_chat(cid, path) == messages
    assert len(list_chats(path)) == 1
    delete_chat(cid, path)
    assert not list_chats(path)


def test_pdf():
    assert export_chat([{'role': 'user', 'content': 'Hello & <world>'}]).startswith(b'%PDF')


class EmptyIndex:
    def similarity_search_with_score(self, question, k):
        return []


def test_abstain_without_evidence():
    assert answer_question(EmptyIndex(), None, 'Question?')['answer'] == ABSTAIN
