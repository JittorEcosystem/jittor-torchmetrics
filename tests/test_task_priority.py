"""Task priority is maintained once and shared by both generated pages."""
import json
from pathlib import Path
import sys
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import validation_report as report

@pytest.mark.parametrize('reverse',[False,True])
def test_manual_priority_controls_both_languages_and_pages(reverse):
    scope=json.loads((ROOT/'support/scope.json').read_text())
    lock=json.loads((ROOT/'upstream/lock.json').read_text())
    results=json.loads((ROOT/'support/results.json').read_text())
    names=json.loads((ROOT/'support/tasks.json').read_text())
    original=report.make_tasks(scope,lock,names)
    if reverse:names=dict(reversed(list(names.items())))
    tasks=report.make_tasks(scope,lock,names)
    assert [task['id'] for task in tasks]==['unit-tests',*names]
    assert {task['id']:task['cases'] for task in tasks}=={task['id']:task['cases'] for task in original}
    for english in (False,True):
        suffix='.en' if english else ''
        matrix=report.support(tasks,results,english)
        ledger=report.validation(tasks,results,english)
        positions=[matrix.index('](validation'+suffix+'.md#'+report.anchor(task['id'])+')') for task in tasks]
        assert positions==sorted(positions)
        positions=[ledger.index('<a id="'+report.anchor(task['id'])+'"></a>') for task in tasks]
        assert positions==sorted(positions)
        wording='recommended implementation priority' if english else '建议实施优先级'
        assert wording in matrix and wording in ledger


def test_metric_examples_have_independent_tasks_and_complete_coverage():
    scope=json.loads((ROOT/'support/scope.json').read_text())
    lock=json.loads((ROOT/'upstream/lock.json').read_text())
    names=json.loads((ROOT/'support/tasks.json').read_text())
    tasks=report.make_tasks(scope,lock,names)[1:]
    sources=[r['sources'][0] for r in scope['upstream_features'] if r['group']=='examples']
    assert len(tasks)==len(sources)==8
    assert {t['id'] for t in tasks}==set(sources)
    assert all('/blob/' in t['url'] and len(t['cases'])==1 for t in tasks)
    assert list(names)[:2]==['examples/text/rouge.py','examples/text/perplexity.py']
