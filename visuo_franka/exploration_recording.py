"""Ordered handoff of completed, unloaded observations to the host CAD worker."""
import json
import time

from control_recording import QueuedRecorder
from tactile_core import atomic_json


class ExplorationRecorder(QueuedRecorder):
    """One FIFO for the entire activation, drained only after controller stop.

    The writer publishes a request *after* the associated sample file is closed
    and the summary committed. Polling the host never blocks the command loop.
    """
    def __init__(self, control, robot_state):
        super().__init__(control/'events.jsonl', robot_state)
        self.control = control
        self.directory = control.parent/'fixed_aperture'
        self.index = None
        self.response = None

    def _write_row(self, stream, row):
        kind = row['type']
        if kind == 'plan_poll':
            try:
                reply = json.loads((self.directory/'response.json').read_text())
            except FileNotFoundError:
                return
            if reply['request_id'] == row['request_id']:
                self.response = reply
            return
        if kind == 'phase_start':
            self.index = row['index']
        if kind in ('contact_sample', 'phase_start', 'phase_end', 'motion_sample', 'command_sample'):
            folder = self.control/'episodes'/str(self.index)
            folder.mkdir(parents=True, exist_ok=True)
            with (folder/'events.jsonl').open('a') as events:
                super()._write_row(events, row)
            return
        super()._write_row(stream, row)
        if kind == 'episode_result':
            atomic_json(self.control/'episodes'/str(row['index'])/'summary.json', row['result'])
        elif kind == 'plan_request':
            atomic_json(self.directory/'request.json', row['request'])

    def plan(self, previous, robot, origin, tick, clock=time.monotonic, pause=time.sleep):
        request_id = 0 if previous is None else previous+1
        self('plan_request', request=dict(request_id=request_id, previous_episode=previous,
             robot=robot, origin_robot=origin, continuous_controller=True))
        deadline = clock()+60.
        while clock() < deadline:
            tick()
            self.check()
            reply = self.response
            if reply is not None and reply['request_id'] == request_id:
                if reply.get('error'):
                    raise RuntimeError('固定开口规划失败：'+reply['error'])
                return reply['decision']
            self('plan_poll', request_id=request_id)
            pause(.02)
        raise RuntimeError('固定开口规划60秒未返回')
