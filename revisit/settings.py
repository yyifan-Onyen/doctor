"""Generate settings from combinations of activities and occupations."""
from .infer import key
from .sources import DOMAINS
ROLES=['guide','technician','volunteer','driver','receptionist','curator','assistant','advertiser','translator','presenter','teacher','attendee','manager','tourist','inspector','intern','visitor','reporter','editor','exhibitor','coordinator','carpenter','cleaner','safety officer','guest','delivery worker','tour leader','trainee','supervisor','stock clerk','organizer','shop owner','buyer','student','photographer','planner','illustrator','passenger','coach','new employee','logistics manager','cashier','vendor','contractor','sponsor','designer','instructor','technologist','speaker','performer','critic','judge','historian','ticket seller','proofreader','librarian','researcher','gardener','craftsperson','restorer','recruiter','program director','customer','artist','scheduler','first-time participant','security guard','dispatcher','interpreter','landlord','host','steward','parent','tutor','musician','sound engineer','journalist','groundskeeper','competition judge','maintenance worker']
def prompts():
    for topic in sorted(set(DOMAINS)):
        for role in ROLES:
            s=key('context',topic,role)
            yield dict(anchor=topic+'-'+role,seed=s,prompt=f"""Invent one mundane episode involving a {role} who is at a place connected with {topic}. The person finds information by looking at TWO DISTINCT written documents, signs, labels or displays. Pick plausible information that would be written on each object, not actions the person wants to perform. Each object name starts with 'the'. Give each a specific different informational purpose starting with 'find', 'read', 'check' or 'learn'. Make the place distinctive.
Fill the following sentence. 'I was at [place]. I looked at [item one] to [goal one]. I looked at [item two] to [goal two].'
Return ONLY a JSON array containing these five short phrases in that order. No names or commentary. Do not include 'I was at' or 'to' in any slot.""")
