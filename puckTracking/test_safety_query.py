import json
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock
import unittest
from camera_contact import query


class SafetyQueryTests(unittest.TestCase):
    def test_async_error_is_preserved_and_unrelated_state_is_ignored(self):
        messages=[dict(type='safety',event='limit_recovery_failed',reason='unexpected_switch_during_homing'),
                  dict(type='state',id=999,homed=False),
                  dict(type='state',id=1000000000,homed=False,last_home_error='unexpected_switch_during_homing')]
        queue=deque((json.dumps(x)+'\n').encode() for x in messages)
        port=Mock();port.readline.side_effect=lambda:queue.popleft() if queue else b''
        port.reset_input_buffer.side_effect=AssertionError('must preserve queued safety events')
        seen=[]
        client=SimpleNamespace(ser=port,query_sequence=1000000000,safety_query_ids=True,observe_response=seen.append)
        result=query(client,'STATE','state')
        self.assertEqual(result['last_home_error'],'unexpected_switch_during_homing')
        self.assertEqual(seen,messages)
        port.reset_input_buffer.assert_not_called()

    def test_old_state_reply_without_id_is_still_readable(self):
        port=Mock();port.readline.return_value=b'{"type":"state","homed":false}\n'
        client=SimpleNamespace(ser=port,query_sequence=1000000000,safety_query_ids=False,observe_response=lambda obj:None)
        self.assertFalse(query(client,'STATE','state')['homed'])


if __name__=='__main__': unittest.main()
