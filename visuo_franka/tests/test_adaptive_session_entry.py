"""Check session wiring with real geometry validation and no hardware entry."""
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest
import trimesh

from test_tactile import calibrated_geometry, geometry_template


@pytest.mark.parametrize('mode', ['check', 'preflight', 'blocked_execute'])
def test_explicit_adaptive_entry_checks_before_handoff_and_forwards_full_cycle(tmp_path, mode):
    root = Path(__file__).resolve().parents[2]
    task = tmp_path/'project'
    session = task/'calibration_handoff_20261017/results/session'
    session.mkdir(parents=True)
    source = root/'calibration_handoff_20261017/results/tactile_reconnect_20261215_140923/run_adaptive.sh'
    if not source.exists():
        pytest.skip('Requires local adaptive session wrapper')
    shutil.copyfile(source, session/'run_adaptive.sh')
    scripts = task/'visuo_franka'
    scripts.mkdir()
    for name in ('python.sh', 'adaptive_small_step_worker.py'):
        (scripts/name).symlink_to(root/'visuo_franka'/name)
    # Crossing either boundary leaves evidence; neither opens any hardware.
    marker = session/'handoff.txt'
    (session/'stop_live_capture.py').write_text(
        'from pathlib import Path\nPath('+repr(str(marker))+').write_text("handoff")\n')
    (scripts/'tactile_scan.sh').write_text('''#!/usr/bin/env bash
python3 - "$@" <<'PY'
import json, os, sys
from pathlib import Path
Path(os.environ['ENTRY_REPORT']).write_text(json.dumps(dict(
    arguments=sys.argv[1:], baseline=os.environ['VISUO_TACTILE_BASELINE'],
    mapping=os.environ['VISUO_TACTILE_MODULE_MAP'])))
PY
''')
    config, _ = calibrated_geometry(tmp_path)
    for key, side in [('13', -1), ('17', 1)]:
        config['modules'][key].update(taxel_order_verified=True, inward_normal_sensor=[0., side, 0.])
    if mode == 'blocked_execute':
        config = geometry_template()
    geometry = tmp_path/'geometry.json'
    geometry.write_text(json.dumps(config))
    mesh = tmp_path/'object.obj'
    trimesh.creation.box(extents=[30, 50, 40]).export(mesh)
    output = tmp_path/'invocation.json'
    env = dict(os.environ, VISUO_TACTILE_GEOMETRY=str(geometry),
               VISUO_TACTILE_CAD=str(mesh), ENTRY_REPORT=str(output))
    args = {'check': [], 'preflight': ['--preflight'],
            'blocked_execute': ['--execute', '--path-clear']}[mode]
    result = subprocess.run(['bash', str(session/'run_adaptive.sh'), *args],
                            env=env, capture_output=True, text=True, timeout=20)
    if mode == 'blocked_execute':
        assert result.returncode == 4 and '安装变换' in result.stderr
    else:
        assert result.returncode == 0, result.stderr
    if mode != 'preflight':
        assert not marker.exists() and not output.exists()
    else:
        assert marker.read_text() == 'handoff'
        actual = json.loads(output.read_text())
        assert actual['arguments'] == ['--adaptive-small-steps', '--continuous-close',
                                      '--bilateral-contact', '--relative-unload']
        assert actual['baseline'] == str(session/'formal/tactile/baseline.json')
        assert actual['mapping'] == str(session/'module_map.json')
