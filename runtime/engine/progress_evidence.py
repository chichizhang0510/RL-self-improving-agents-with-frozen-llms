"""Learn observed batch-output patterns. Never persist code, arguments or result values."""
from __future__ import annotations
import ast
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import re


@dataclass(frozen=True)
class Batch:
    tool: str
    count: int
    size: int
    variable: str
    output_mode: str


def batch(cell):
    # AppWorld adapter: only bind an unambiguous successful paginated read.
    calls = cell['calls']
    if len(calls) < 2 or not all(c['success'] for c in calls):
        return
    tools = {c['app']+'.'+c['action'] for c in calls}
    if len(tools) != 1:
        return
    api = tools.pop()
    if not api.split('.')[1].startswith(('show_', 'search_', 'list_', 'get_')):
        return
    pages = [c['arguments'].get('page_index') for c in calls]
    if not all(type(i) is int for i in pages) or len(set(pages)) != len(calls):
        return
    try:
        tree = ast.parse(cell['code'])
    except SyntaxError:
        return
    for loop in tree.body:
        if not isinstance(loop,(ast.For,ast.While)):
            continue
        items = [s.targets[0].id for s in loop.body if isinstance(s,ast.Assign)
                 and isinstance(s.targets[0],ast.Name) and isinstance(s.value,ast.Call)
                 and ast.unparse(s.value.func)=='apis.'+api]
        if len(items)!=1:
            continue
        names = {n.func.value.id for n in ast.walk(loop) if isinstance(n,ast.Call)
                 and isinstance(n.func,ast.Attribute) and n.func.attr=='extend'
                 and isinstance(n.func.value,ast.Name) and len(n.args)==1
                 and isinstance(n.args[0],ast.Name) and n.args[0].id==items[0]}
        if len(names)!=1:
            continue
        name = names.pop()
        if not re.fullmatch('[a-zA-Z_][a-zA-Z_0-9]{0,63}',name):
            continue
        prints=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)
                and n.func.id=='print']
        count=any(isinstance(s,ast.Expr) and s.value in prints and len(s.value.args)==1
                  and ast.unparse(s.value.args[0])==f'len({name})' for s in tree.body[tree.body.index(loop)+1:])
        mode='count_only' if count and len(prints)==1 else 'count_and_more' if count else 'other'
        return Batch(api,len(calls),len(cell['output']),name,mode)


def writeback(graph, event, source):
    if not event or event.size>1024 or event.output_mode=='other':
        return
    node='batch:'+event.tool+':'+event.output_mode
    refs=graph['nodes'].setdefault(node,{})
    key=source['episode']+'#'+str(source['turn'])
    row=dict(source, calls=event.count, chars=event.size)
    if key in refs and refs[key]!=row:
        raise ValueError('conflicting observation')
    refs[key]=row
    case='case:'+source['case']
    for src,dst,kind in [('entrance:memory',case,'memory_episode'),(case,node,'observed_output'),
                          ('tool:'+event.tool,node,'observed_output')]:
        graph['edges'][src+'|'+dst]={'src':src,'dst':dst,'relation':kind}


def choose(graph,event,task,cutoff):
    options=[]
    for edge in graph['edges'].values():
        if edge['src']!='tool:'+event.tool:
            continue
        node=edge['dst']
        refs=[r for r in graph['nodes'][node].values() if r['task']!=task
              and datetime.fromisoformat(r['time'].replace('Z','+00:00')) < cutoff]
        passed=[r for r in refs if r['outcome']=='passed']
        if passed:
            options.append((not node.endswith(':count_only'),-len({r['task'] for r in passed}),node,refs))
    if options:
        _,_,node,refs=min(options)
        return node,refs


def detect(cell,prompt):
    if '[TRIMMED HISTORY]' not in prompt or len(cell['output'])<len(prompt):
        return
    event=batch(cell)
    if event and event.tool.split('.')[-1] not in prompt:
        return event


def render(event,choice,arm):
    if arm=='none':
        return ''
    state=(f'Previous execution already completed {event.count} successful page calls to {event.tool}. '
           f'Output was trimmed. Check whether the collected list {event.variable} is still available.')
    if arm=='status' or not choice:
        return state
    mode='only the list length' if choice[0].endswith(':count_only') else 'the length with limited output'
    return state+f' In an earlier successful task with this API, the agent retained results in memory and printed {mode}.'
