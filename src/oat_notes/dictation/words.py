"""Words that are capital only because they open a sentence.

An allow-list, so that a name stays capitalised unless it is also one of these.
Days, months and words that are as often names (will, may, long, price) or
products (windows, teams, drive) are left off.
"""

from __future__ import annotations

_VERBS = """
accept add agree allow answer appear apply approve arrange ask assign assume
attach avoid become begin believe block book borrow break bring build buy call
cancel carry catch cause change charge chat check choose clean clear click
close collect come commit compare complete confirm connect consider contact
continue copy correct cost count cover create cut deal decide delay delete
deliver depend deploy describe design discuss draft drink drive drop eat edit
email end enjoy enter expect explain fail feel fetch fill find finish fit fix
flag fly focus follow forget forward get give go grab grow guess handle happen
hate have head hear help hide hit hold hurry ignore imagine improve include
increase install invite involve join jump keep kick kill know land last laugh
launch lead learn leave lend let lie lift like link list listen live load lock
log look lose love make manage matter mean measure meet mention merge message
mind miss move need note notice offer open order organise organize own pack
pass paste pause pay pick ping plan play point post prefer prepare present
press prevent print produce promise propose protect prove provide publish pull
push put raise reach read realise realize receive recommend record reduce
refer refuse release remain remember remind remove rename repeat replace reply
report request require reschedule reset resolve rest restart return review
revert ride ring rise roll run save say schedule search see seem select sell
send serve set share ship shop show shut sign sing sit skip sleep slow sort
sound speak spell spend split stand start stay step stick stop study submit
suggest suit summarise summarize support suppose sync take talk taste teach
tell tend test text thank think throw tie touch track train travel treat try
turn type understand undo update upgrade upload use verify visit vote wait
wake walk want warn wash watch wear win wish wonder work worry wrap write
"""

_IRREGULAR_FORMS = """
ate became been began begun bought broke broken brought built came caught
chose chosen cut did done drank drew drove driven eaten fell felt fit flew
flown forgot forgotten found gave given got gotten grew grown had heard held
hid hidden hit hurt kept knew known laid led left lent lost made meant met paid
put ran read rang ridden risen rode said sang sat saw seen sent set shipped
shipping shown shut slept sold sent spent split spoke spoken stood stopped
stopping stuck taken taught thought threw thrown told took tried tries
understood went woke woken won wore worn written wrote getting putting running
setting cutting hitting letting sitting beginning planned planning dropped
dropping skipped skipping submitted submitting committed committing referred
preferred shopping wrapped wrapping flagged logged logging tagged
"""

_OTHER = """
a about above absolutely across actually after afterwards again against ago
ahead all almost alone along already alright also although always am among an
and annoying another any anybody anyone anything anyway anywhere apart are
around as asap at available awake away awesome awful back bad basically be
because before behind being below beside besides best better between beyond
big both bottom brief broken busy but by can cannot ca certain certainly cheap
close cold common completely confused cool correct could currently dead
definitely different difficult directly do does doing done double down during
each earlier early easier easy either else elsewhere empty enough entire
entirely especially even evening eventually ever every everybody everyone
everything everywhere exactly except excited expensive extra fair false far
fast fewer few final finally fine first five for forever four free fresh from
front full fully funny further future generally glad good gone great half
happy hard hardly has hate he hello hence her here hers herself hey hi high
him himself his honestly hopefully hot how however huge i'm if important
impossible in incorrect indeed inside instead interesting into is it its itself
just kind last late lately later latter least less likely literally little
live loads local long longer loose lot loud low lucky mainly many maybe me
mean meanwhile might mine minor missing more moreover morning most mostly much
must my myself near nearly necessary neither never nevertheless new next nice
night nine no nobody none nope nor normal normally not nothing now nowhere
obviously odd of off often oh ok okay old on once one only onto open or
originally other others otherwise ought our ours ourselves out outside over
overall own partly past perfect perfectly perhaps personally please plenty
plus pretty previous previously primarily prior private probably proper public
quick quickly quiet quite rarely rather ready real really reasonable recent
recently regarding regardless regular relatively right roughly sad safe same
second secondly seriously seven several shall she short shortly should
similar simple simply since single six slightly slow slowly small so some
somebody somehow someone something sometime sometimes somewhat somewhere soon
sorry sort specifically still strange strong such sudden suddenly super sure
surely ten than thankfully thanks that the their theirs them themselves then
there therefore these they thing things third this those though three through
throughout thus tight till time tiny tired to today together tomorrow tonight
too top totally toward towards true truly twice two typically ugly unable
under underneath unfortunately unless unlikely until unusual up upon us useful
useless usual usually various very via was way we weak weekly weird welcome
well were what whatever when whenever where whereas wherever whether which
while whilst who whoever whole whom whose why wide with within without wo
wonderful worse worst worth would wrong yeah year yep yes yesterday yet you
your yours yourself yourselves zero
"""

_NOUNS = """
account agenda amount area article bit board body box branch budget bug build
business button car case cause chance change channel chart client code comment
company computer contract cost couple course customer data date day deadline
deal deck demo description design detail device doc document door draft email
end error evening event example fact feature feedback field figure file folder
food form friend game goal group guy half hand head help home hour house idea
image info input issue item job key kind kitchen laptop layout level life line
link list lot lunch machine manager meeting member message method minute model
money month morning name need network news night note notes number office
option order output owner paper part party password people person phone photo
picture piece place plan point policy price printer problem process product
program project proposal question quote rate reason record release report
request response result review road room rule sales schedule screen section
server service set settings setup side sign site size software source space
spec staff stage state status step stuff subject summary support system table
task team term test text thing thought ticket time title tool topic town
trip type update user value version video view voice wall website week weekend
window work world year
"""

_ALSO_NAMES = """
best chance day drew field fields guy house little long love price skip
docs drive office page pages teams windows
march mason may will
"""


def _regular_forms(verb: str) -> tuple[str, ...]:
    stem = verb.removesuffix("e")
    return (verb, f"{verb}s", f"{verb}es", f"{stem}ed", f"{stem}ing", f"{verb}ing")


ORDINARY_WORDS = frozenset(
    [form for verb in _VERBS.split() for form in _regular_forms(verb)]
    + _IRREGULAR_FORMS.split()
    + _OTHER.split()
    + [form for noun in _NOUNS.split() for form in (noun, f"{noun}s")]
) - frozenset(_ALSO_NAMES.split())
