"""Explicit Pico HOME only (optional --park), or read-only switch inspection."""
import argparse
import json
import math
import time


def send(port,message):
    data=(json.dumps(message,allow_nan=False,separators=(',',':'))+'\n').encode()
    if len(data)>255: raise ValueError('Command exceeds firmware input limit')
    if port.write(data)!=len(data): raise OSError('Incomplete serial write')
    port.flush()


def receive(port,deadline):
    while time.monotonic()<deadline:
        line=port.readline()
        if not line: continue
        try: obj=json.loads(line.decode())
        except (ValueError,UnicodeDecodeError): continue
        if isinstance(obj,dict): return obj
    raise TimeoutError('Pico did not reply before timeout')


def run(port,home=False,timeout=600):
    if not math.isfinite(timeout) or timeout<=0: raise ValueError('Positive finite timeout required')
    port.reset_input_buffer()
    send(port,dict(id=1,cmd='SWITCHES'))
    deadline=time.monotonic()+3
    while True:
        reply=receive(port,deadline)
        if reply.get('id')==1 and reply.get('status')=='ERROR':
            raise RuntimeError('Switch query rejected: '+reply.get('reason','unknown'))
        if reply.get('id')==1 and reply.get('status')=='SWITCHES': break
    print(json.dumps(reply,indent=2),flush=True)
    if not home: return reply
    if reply.get('homing_enabled') is not True:
        raise RuntimeError('Firmware homing is disabled: complete settings and regenerate/rebuild firmware first')
    if reply.get('limit_interrupt') is not True or reply.get('limit_recovery')!='home_only':
        raise RuntimeError('Updated interrupt/home-only safety firmware required; no HOME sent')
    # An explicit --home invocation authorizes this command. No default motion.
    submitted=False
    try:
        submitted=True
        send(port,dict(id=2,cmd='HOME'))
        deadline=time.monotonic()+timeout
        while True:
            reply=receive(port,deadline)
            if reply.get('id')!=2: continue
            print(json.dumps(reply),flush=True)
            if reply.get('status')=='ERROR':
                detail=reply.get('reason','homing_failed')
                if reply.get('unexpected_switches'):
                    names=', '.join('{} (GP{})'.format(s['name'],s['gpio'])
                                    for s in reply['unexpected_switches'])
                    detail+=': '+names+'; axis={}, phase={}'.format(reply.get('axis'),reply.get('phase'))
                raise RuntimeError(detail)
            if reply.get('status')=='DONE': break
        send(port,dict(cmd='STATE'))
        deadline=time.monotonic()+3
        while True:
            state=receive(port,deadline)
            if state.get('type')=='state' and state.get('homed') is True and state.get('moving') is False:
                print('HOMED POSITION (step-count estimate)',json.dumps(state),flush=True)
                return state
    except BaseException:
        if submitted:
            try: send(port,dict(id=3,cmd='STOP'))
            except Exception: pass
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',required=True)
    parser.add_argument('--home',action='store_true',help='Actually request homing; without this only reads switches')
    parser.add_argument('--no-park',action='store_true',help='Compatibility option: suppress an explicit --park')
    parser.add_argument('--park',action='store_true',help='Explicitly park after HOME; default is HOME only')
    parser.add_argument('--timeout',type=float,default=600,help='Host wait timeout in seconds; firmware has independent phase bounds')
    args=parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout<=0: parser.error('--timeout must be positive and finite')
    import serial
    with serial.Serial(args.port,115200,timeout=.1,write_timeout=1) as port:
        run(port,home=args.home,timeout=args.timeout)
    if args.home and args.park and not args.no_park:
        from pathlib import Path
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'puckTracking'))
        from park_paddle import park
        park(args.port)


if __name__=='__main__': main()
