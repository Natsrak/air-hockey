"""Interactive input-only verification: press and release each named physical switch."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time
from datetime import datetime,timezone


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',required=True)
    parser.add_argument('--seconds',type=float,default=180)
    args=parser.parse_args()
    if args.seconds<=0: parser.error('Positive test duration required')
    settings=json.loads(Path(__file__).with_name('homing_settings.json').read_text())
    expected=[(s['name'],s['gpio']) for s in settings['switches'] if s.get('installed')]
    digest=hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()[:16]
    import serial
    # No HOME, MOVE, SET_POS or motor commands are sent by this test.
    with serial.Serial(args.port,115200,timeout=.1,write_timeout=1) as port:
        port.write(b'?\n'); port.flush()
        deadline=time.monotonic()+args.seconds
        matched=False; initial={}; index=0; pressed=False; ready=False
        pattern=re.compile(r'^(\w+)\s+GP(\d+)\s+(PRESSED / OPEN|released / closed)$')
        while time.monotonic()<deadline:
            line=port.readline().decode('utf8',errors='replace').strip()
            if not line:continue
            print(line,flush=True)
            if line.startswith('SETTINGS '):
                if line.split()[-1]!=digest:raise RuntimeError('Test firmware/settings digest differs; regenerate and reflash input test')
                matched=True
            m=pattern.match(line)
            if not m:continue
            name,pin,label=m.group(1),int(m.group(2)),m.group(3)
            mapping=dict(expected)
            if mapping.get(name)!=pin:raise RuntimeError('Unexpected switch/pin: '+line)
            if not ready:
                initial[name]=label
                if matched and len(initial)==len(expected):
                    if any(v!='released / closed' for v in initial.values()):
                        raise RuntimeError('Release all switches before starting; check NC wiring if input remains open')
                    ready=True
                    print('PRESS THEN RELEASE: {} (GP{})'.format(*expected[index]),flush=True)
                continue
            target=expected[index][0]
            if name!=target:
                # Repeated full-state listings are harmless; an unexpected press is not.
                if label=='PRESSED / OPEN':raise RuntimeError('Pressed '+name+' while expecting '+target+'; check wiring/physical labels')
                continue
            if label=='PRESSED / OPEN':pressed=True
            elif pressed:
                print('PASS '+target,flush=True); index+=1; pressed=False
                if index==len(expected):
                    receipt=dict(verified_utc=datetime.now(timezone.utc).isoformat(),port=args.port,
                                 settings_digest=digest,result='all_switches_passed',
                                 switches=[dict(name=n,gpio=g,pressed=True,released=True) for n,g in expected])
                    Path(__file__).with_name('limit_switch_check').joinpath('last_result.json').write_text(json.dumps(receipt,indent=2)+'\n')
                    print('ALL SIX SWITCHES PASS: correct GPIOs, press and release observed in order',flush=True)
                    return
                print('PRESS THEN RELEASE: {} (GP{})'.format(*expected[index]),flush=True)
        raise TimeoutError('Test incomplete: {}/{} switches passed'.format(index,len(expected)))


if __name__=='__main__':main()
