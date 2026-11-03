"""Keep official gallery examples visible as semantic metric tasks."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import upstream_inventory as inventory
import feature_inventory as features
import support_matrix as matrix


def test_gallery_cells_are_runnable_without_main_guards():
    lock,catalog=inventory.check()
    examples=[e for e in catalog['entries'] if e['kind']=='example']
    assert len(examples)==8
    assert all(e['runnable'] for e in examples)
    discovered=features.discover(catalog)
    assert {e['source'] for e in examples}=={r['sources'][0] for r in discovered if r['group']=='examples'}


def test_readme_and_helper_module_do_not_become_tasks(tmp_path):
    (tmp_path/'examples').mkdir()
    (tmp_path/'examples/helper.py').write_text('def helper():\n    return metric()\n')
    (tmp_path/'examples/gallery.py').write_text('score = metric(prediction, target)\n')
    lock={'repository':'https://example.invalid','commit':'abc','files':{'examples/helper.py':'unused','examples/gallery.py':'unused'}}
    entries=inventory.derive(tmp_path,lock)['entries']
    assert {row['source']:row['runnable'] for row in entries}=={'examples/gallery.py':True,'examples/helper.py':False}


def test_support_uses_vllm_directory_template_and_device_links():
    lock,catalog=inventory.check()
    scope=json.loads((ROOT/'support/scope.json').read_text())
    results=json.loads((ROOT/'support/results.json').read_text())
    tasks=matrix.report_inputs(scope)
    assert tasks[0]['id']=='unit-tests'
    assert {task['id'] for task in tasks[1:]}=={e['source'] for e in catalog['entries'] if e['kind']=='example' and e['runnable']}
    assert [task['id'] for task in tasks[1:]]==list(json.loads((ROOT/'support/tasks.json').read_text()))
    assert all('/blob/' in task['url'] for task in tasks[1:])
    for english in (False,True):
        support=matrix.render(scope,results,lock,catalog,english)
        validation=matrix.render_validation(scope,results,lock,catalog,english)
        assert 'NVIDIA / CUDA' in support and 'AMD / ROCm' in support
        assert '## ' not in support
        assert validation.index('<a id="unit-tests">') < validation.index('Host contracts:' if english else '主机契约：')
