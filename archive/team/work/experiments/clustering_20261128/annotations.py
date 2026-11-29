"""Human interpretations from keywords AND central/random excerpts; not training labels."""
from pathlib import Path
import json
P=Path(__file__).resolve().parent

LABELS={
'topic_en128_cos__kmeans_full__32':[
('Education and children','topic'),('Health and care','topic'),('War Iraq and military security','topic'),
('School achievements and awards','topic'),('US floor negotiations','procedure'),('UK party competition','rhetoric'),
('Police and crime','topic'),('International and national statements','mixed'),('Retrospective voting statements','procedure'),
('Inviting agreement and questioning','rhetoric'),('Members titles and geographic references','mixed'),('Points of order','procedure'),
('Tributes and public service','topic'),('European Union and treaties','topic'),('People work and support','mixed'),
('The word new across different contexts','artifact'),('Taxation and household income','topic'),('Unanimous consent requests','procedure'),
('Energy and climate','topic'),('Advocacy for legislation','mixed'),('Local government and housing','topic'),
('Committee meeting authorizations','procedure'),('General debate and reports','mixed'),('Industry and trade','topic'),
('Generic intentions and assurances','mixed'),('US partisan argument','rhetoric'),('Human rights and freedoms','topic'),
('Budget spending and debt','topic'),('Passing bills and reconsidering motions','procedure'),('Veterans and remembrance','topic'),
('Small businesses','topic'),('Northern Ireland','topic')],
'topic_fr128_cos__kmeans_full__32':[
('Social housing','topic'),('Durations ages and numbers of years','mixed'),('Appropriations and amounts of public funding','topic'),
('General debate','mixed'),('France and international affairs','topic'),('Businesses employment and labour','topic'),
('Drafting legal text','procedure'),('Session agenda and parliamentary rules','procedure'),('Local government finance','topic'),
('Direct addresses and challenges','rhetoric'),('Generic implementation language','mixed'),('Social security and its financing','topic'),
('Education children and schools','topic'),('Lists of amendment sponsors','procedure'),('Municipalities and intermunicipal bodies','topic'),
('The phrase bon sens and related uses','mixed'),('Legal arguments and commission opinions','mixed'),
('The phrase lutte contre across different policies','rhetoric'),('Standard tax compensation clauses','procedure'),
('Healthcare and medical professionals','topic'),('Disability eldercare and dependence','topic'),
('Communist group amendment sponsorship','procedure'),('Budget deficit and public finances','topic'),('Energy and electricity','topic'),
('Agriculture and producers','topic'),('European Union','topic'),('Requests for formal divisions','procedure'),
('Socialist group amendment sponsorship','procedure'),('The phrase certain nombre','artifact'),
('Territorial and overseas development','mixed'),('Applause protests and stage cues','rhetoric'),('Finance bill debate','mixed')],
'glove50_cos__kmeans_full__32':[
('Care families and public needs','topic'),('Government and ministers','mixed'),('Generic debate and intentions','mixed'),
('Giving the floor for an amendment','procedure'),('Money taxation and numerical amounts','topic'),('Maintaining or withdrawing amendments','procedure'),
('Thanks and short requests','mixed'),('Yielding and requesting recorded votes','procedure'),('Committee and ministerial business','mixed'),
('Yielding speaking time','procedure'),('Legal drafting','procedure'),('Giving the floor and ministerial questions','procedure'),
('Legislation and amendment arguments','mixed'),('Yielding with permission to revise remarks','procedure'),('Broad argument in French','mixed'),
('Motions consent and reconsideration','procedure'),('Brief evaluative reactions','rhetoric'),('Time reservations and addresses','procedure'),
('Brief agreement and evaluation','rhetoric'),('Brief confirmations and inquiries','mixed'),('Tributes honours and remembrance','topic'),
('Short direct addresses','mixed'),('Giving the floor to named speakers','procedure'),('Development services and funding','mixed'),
('UK parliamentary addresses and debate','mixed'),('Supporting amendments and other requests','mixed'),('General spoken argument','mixed'),
('Short lexical outliers and names','artifact'),('Unanimous consent and adjournment','procedure'),('Putting amendments to the vote','procedure'),
('Senate amendment sponsor lists','procedure'),('Short denials and challenges','mixed')],
}

def main():
    out={run:{str(i):dict(title=title,kind=kind) for i,(title,kind) in enumerate(rows)} for run,rows in LABELS.items()}
    (P/'annotations.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
