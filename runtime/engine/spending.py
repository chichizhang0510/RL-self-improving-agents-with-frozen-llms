import fcntl,json,os
def change(out,limits,cost,settle=None):
    with (out/'reserve.json').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        f.seek(0)
        state=json.loads(f.read() or '{"calls":0,"usd":0}')
        if settle is None:
            if state['calls']>=limits['calls'] or state['usd']+cost>limits['usd_stop']:return False
            state['calls']+=1
            state['usd']+=cost
        else:
            state['usd']+=settle-cost
        f.seek(0);f.truncate();json.dump(state,f);f.flush();os.fsync(f.fileno())
    return True
