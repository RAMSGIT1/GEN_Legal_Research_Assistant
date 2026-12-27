"""Run: OPENAI_API_KEY=... python -m eval.run_eval --model MODEL"""
import argparse
import json
import os
from pathlib import Path
from src.documents import load_document, chunk_documents
from src.providers import make_embeddings, make_chat, LOCAL_MODELS
from src.rag import build_index, answer_question, ABSTAIN


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--output', default='eval/results.json')
    args = p.parse_args()
    key = os.environ.get('OPENAI_API_KEY')
    if not key:
        p.error('Set OPENAI_API_KEY in your environment.')
    root = Path(__file__).parent
    file = root / 'demo_law.txt'
    docs = load_document(file.name, file.read_bytes())
    index = build_index(chunk_documents(docs), make_embeddings('Local Sentence Transformers', LOCAL_MODELS[0]))
    llm = make_chat(args.model, key)
    results = []
    for item in json.loads((root / 'questions.json').read_text()):
        out = answer_question(index, llm, item['question'])
        answered = out['answer'] != ABSTAIN
        results.append({**item, 'answered': answered, 'expected_behavior_met': answered == item['answerable'],
                        'has_citations': bool(out['sources']), 'answer': out['answer'], 'sources': out['sources']})
    Path(args.output).write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(f"Expected answer/abstain behavior: {sum(r['expected_behavior_met'] for r in results)}/{len(results)}")
    print(f'Results: {args.output}. Review factual accuracy and citations manually.')


if __name__ == '__main__':
    main()
