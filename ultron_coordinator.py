"""One conversation, one active task, two presenters. Never repeat an action on handoff."""
import re
import threading
from dataclasses import dataclass

from ultron_task import classify
from ultron_wake import LUNA_HANDOFF, strip

LABELS = {
    'listening':'Listening', 'thinking':'Thinking', 'coding':'Writing code',
    'searching':'Searching', 'processing':'Working', 'celebrating':'Finished',
    'confused':'Needs attention', 'idle':'Ready'
}
STATUS = re.compile(r"(?:what(?:'s| is| are) (?:ultron|luna|you) (?:doing|working on)(?: right now)?|(?:task |current )status|how(?:'s| is) (?:it|the task) going)",re.I)
SWITCH = re.compile(r"(?:let |have )?(luna|ultron) (?:handle (?:it|this|that)|take over)|(?:hand|pass) (?:it|this|that) (?:(?:over|back) )?to (luna|ultron)",re.I)
BANTER = re.compile(r"(?:turn )?banter (on|off|now)[.!?]*",re.I)
CODE = re.compile(r'\b(?:cod(?:e|ing)|debug|refactor|programming|python|typescript|javascript|rust|script|unit tests?|function|implement|repository|compile)\b',re.I)
SEARCH = re.compile(r'\b(?:search(?:ing)?|lookup|look up|research|find|browsing|googl(?:e|ing))\b',re.I)


def route(text,luna):
    clean=strip(text).strip()
    # A second mic capture after a wake prompt can contain the whole greeting.
    if LUNA_HANDOFF.fullmatch(clean):
        return "let Luna take over",True
    direct=re.match(r"^(?:hey\s+)?luna[,!: ]+(.+)$",clean,re.I|re.S)
    if direct and not SWITCH.fullmatch(clean.rstrip('.?! ')):
        clean,luna=direct[1].strip(),True
    elif clean!=text.strip():
        luna=False
    delegate=re.match(r"^(?:(?:please )?(?:ask|tell|have|get) (luna|ultron) (?:to )?|(?:delegate|hand off) to (luna|ultron)[:, ]+)(.+)$",clean,re.I|re.S)
    if delegate:
        clean=delegate[3].strip()
        luna=(delegate[1] or delegate[2]).lower()=='luna'
    # The voice listener can already have consumed "Hey Luna" or "Ultron".
    if re.fullmatch(r"(?:please )?(?:take\s*over|handle (?:it|this|that))[.!?]*",clean,re.I):
        clean = "let Luna take over" if luna else "let Ultron take over"
    return clean or text,luna


def panel_control(text):
    """Only side requests can pass a pending panel turn without replacing it."""
    clean,_ = route(text,True)
    if BANTER.fullmatch(clean):
        return 'banter'
    clean = clean.rstrip(' .?!')
    if STATUS.fullmatch(clean):
        return 'status'
    match = SWITCH.fullmatch(clean)
    if match:
        return 'handoff' if (match[1] or match[2]).lower()=='luna' else 'handoff_ultron'


def activity(text,intent=''):
    if intent=='files' and re.match(r'^index\b',text,re.I):
        return 'processing'
    if intent=='tool' and re.search(r'\b(?:web|news|documents) search\b|\bsearch documents\b',text,re.I):
        return 'searching'
    if SEARCH.search(text) or intent=='web_research':
        return 'searching'
    if CODE.search(text):
        return 'coding'
    return 'thinking' if intent in ('conversation','factual','follow_up','memory') else 'processing'


@dataclass
class Turn:
    luna: bool
    mode: str
    intent: str
    progress: tuple = (0,0)
    outcome: str = ''
    error: bool = False
    @property
    def executor(self):
        if self.mode=='coding' or self.intent in ('document_create','document_edit','desktop','multi_step','files'):
            return 'Ultron'
        return 'Luna' if self.luna else 'Ultron'


class Coordinator:
    def __init__(self):
        self.lock=threading.RLock()
        self.current=None
        self.send=None
        self.listening=False
        self.last='No task is running.'
        self.last_event=None

    def _emit(self,mode):
        turn=self.current
        owner=turn.executor if turn else 'Ultron'
        progress=turn.progress if turn else (0,0)
        event=dict(kind='activity',mode=mode,owner=owner,progress=progress,label=LABELS[mode],
                   presenter='Luna' if turn and turn.luna else 'Ultron')
        if event!=self.last_event:
            if self.send:
                self.send(event)
            self.last_event=event

    def begin(self,text,luna):
        with self.lock:
            intent=classify(text)
            self.current=Turn(luna,activity(text,intent),intent)
            self.listening=False
            self._emit(self.current.mode)
            return self.current

    def control(self,text):
        """Answer without starting a second job or cancelling the running one."""
        query=text.rstrip(' .?!')
        with self.lock:
            turn=self.current
            if STATUS.fullmatch(query):
                if not turn:
                    return self.last
                who=turn.executor
                done,total=turn.progress
                detail=f' {done} of {total} planned steps finished.' if total else ''
                if who=='Ultron' and turn.luna:
                    detail+=' Luna will report back.'
                return f'{who} is {LABELS[turn.mode].lower()}.{detail}'
            switch=SWITCH.fullmatch(query)
            if switch:
                if not turn:
                    return 'There’s no active task to hand over. You can ask either of us for the next one.'
                turn.luna=(switch[1] or switch[2]).lower()=='luna'
                self._emit(turn.mode)
                return ('Luna' if turn.luna else 'Ultron')+' will take over the reply. The same task is still running.'

    def state(self,state):
        with self.lock:
            if state in ('listening','recognizing'):
                self.listening=True
                self._emit('listening' if state=='listening' else 'thinking')
            elif self.listening:
                self.listening=False
                self._emit(self.current.mode if self.current else 'idle')

    def tool(self,event):
        with self.lock:
            turn=self.current
            if not turn:
                return
            if event.get('status')=='error':
                turn.error=True
            if event.get('status')!='running':
                return
            name=event.get('name','').replace('_',' ')
            turn.mode=activity(name,'tool')
            self._emit(turn.mode)

    def scheduled(self,event):
        with self.lock:
            if event['status']=='running' and not self.current:
                self.current=Turn(False,'processing','schedule')
                self._emit('processing')
            elif self.current and self.current.intent=='schedule':
                self.current.outcome='done' if event['status']=='done' else 'failed'
                self.finish(self.current,'Scheduled routine')

    def task(self,turn,snapshot):
        with self.lock:
            if not turn or turn is not self.current:
                return
            steps=snapshot.get('steps',[])
            running=next((s for s in reversed(steps) if s.get('status')=='running'),{})
            turn.progress=(sum(s.get('status') in ('verified','done') for s in steps),len(steps))
            status=snapshot.get('status','running')
            if status!='running':
                turn.outcome=status
                turn.error=turn.error or bool(snapshot.get('error')) or any(s.get('status')=='failed' for s in steps)
                return
            detail=snapshot.get('activity') or running.get('title','')
            if running.get('capability')=='web' or SEARCH.search(detail):
                turn.mode='searching'
            elif CODE.search(detail):
                turn.mode='coding'
            elif running and turn.mode!='coding':
                turn.mode='processing'
            self._emit(turn.mode)

    def finish(self,turn,answer):
        with self.lock:
            if turn is not self.current:
                return False
            if turn.outcome=='cancelled' or turn.intent=='stop':
                mode,self.last='idle','The last task was stopped.'
            elif turn.error or turn.outcome in ('failed','needs_input') or re.match(
                    r"^(?:I (?:couldn.t|can.t|wasn.t able|could not)|error\b|failed\b|unable to|sorry\b)",answer or '',re.I):
                mode='confused'
                self.last='The last request needs attention. Check the reply in Ultron.'
            elif turn.outcome=='done' and answer and (turn.mode in ('coding','searching') or turn.intent not in ('conversation','factual','follow_up')):
                mode,self.last='celebrating','The last task finished. Nothing is running.'
            else:
                mode,self.last='idle','The last reply is ready. Nothing is running.'
            self._emit(mode)
            self.current=None
            return True

    def stop(self):
        with self.lock:
            self.current=None
            self.listening=False
            self.last='The last task was stopped.'
            self._emit('idle')
