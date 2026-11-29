# Reviewed parliamentary speech clusters

Names are interpretations of keywords plus central and random excerpts. They are not emotion labels. Cluster IDs are local to a configuration. Best Jaccard matches need not be one to one; seed matches average two refits on the same fit-disjoint validation rows. GMM matches use all rows in the view.

## Native English topic SVD 128

Full k means with 32 clusters.

| ID | Interpretation | Type | n | Keywords | Seed Jaccard | GMM Jaccard |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | Education and children | topic | 1678 | schools, education, children, teachers, parents | 0.46 | 0.45 |
| 1 | Health and care | topic | 2354 | health, care, patients, nhs, hospital | 0.87 | 0.76 |
| 2 | War Iraq and military security | topic | 2106 | iraq, war, forces, weapons, military | 0.16 | 0.34 |
| 3 | School achievements and awards | topic | 981 | school, students, high, team, championship | 0.65 | 0.31 |
| 4 | US floor negotiations | procedure | 3790 | just, senator, think, leader, rules | 0.58 | 0.38 |
| 5 | UK party competition | rhetoric | 2203 | party, labour, conservative, election, opposition | 0.88 | 0.33 |
| 6 | Police and crime | topic | 1175 | police, officers, crime, law enforcement, policing | 0.86 | 0.78 |
| 7 | International and national statements | mixed | 1680 | united states, states america, president united, world, nations | 0.61 | 0.57 |
| 8 | Retrospective voting statements | procedure | 529 | rollcall, voted, yea, present, votes | 0.92 | 0.67 |
| 9 | Inviting agreement and questioning | rhetoric | 3789 | does, agree, accept, friend, minister | 0.77 | 0.66 |
| 10 | Members titles and geographic references | mixed | 3067 | member, hon, north, ranking, east | 0.77 | 0.65 |
| 11 | Points of order | procedure | 1529 | order, point, deputy speaker, house, members | 0.91 | 0.82 |
| 12 | Tributes and public service | topic | 2523 | community, years, honor, county, service | 0.83 | 0.75 |
| 13 | European Union and treaties | topic | 1583 | european, union, countries, treaty, britain | 0.89 | 0.42 |
| 14 | People work and support | mixed | 3834 | people, young, work, number, disabled | 0.39 | 0.55 |
| 15 | The word new across different contexts | artifact | 1529 | new, york, clause, jersey, mexico | 0.34 | 0.23 |
| 16 | Taxation and household income | topic | 1626 | tax, income, credit, cuts, rate | 0.68 | 0.54 |
| 17 | Unanimous consent requests | procedure | 1539 | ask, consent, unanimous, following, senate | 0.63 | 0.45 |
| 18 | Energy and climate | topic | 1200 | energy, gas, oil, renewable, climate | 0.86 | 0.73 |
| 19 | Advocacy for legislation | mixed | 2866 | support, urge, federal, legislation, colleagues | 0.42 | 0.57 |
| 20 | Local government and housing | topic | 2105 | local, authorities, authority, councils, housing | 0.85 | 0.82 |
| 21 | Committee meeting authorizations | procedure | 562 | authorized meet, session senate, meet session, hearing, consent committee | 0.94 | 0.82 |
| 22 | General debate and reports | mixed | 9173 | matter, case, report, clear, house | 0.49 | 0.37 |
| 23 | Industry and trade | topic | 2326 | industry, british, trade, jobs, manufacturing | 0.20 | 0.15 |
| 24 | Generic intentions and assurances | mixed | 1571 | sure, make, want, work, need | 0.44 | 0.66 |
| 25 | US partisan argument | rhetoric | 1902 | american, people, republicans, democrats, congress | 0.32 | 0.08 |
| 26 | Human rights and freedoms | topic | 962 | rights, human, european convention, civil, freedom | 0.13 | 0.75 |
| 27 | Budget spending and debt | topic | 1659 | budget, billion, spending, debt, trillion | 0.54 | 0.65 |
| 28 | Passing bills and reconsidering motions | procedure | 414 | laid table, reconsider, statements, agreed, time passed | 0.68 | 0.84 |
| 29 | Veterans and remembrance | topic | 1231 | men, war, veterans, service, army | 0.44 | 0.24 |
| 30 | Small businesses | topic | 939 | small, businesses, medium, sized, banks | 0.92 | 0.23 |
| 31 | Northern Ireland | topic | 987 | ireland, northern, irish, republic, assembly | 0.97 | 0.50 |

## Native French topic SVD 128

Full k means with 32 clusters.

| ID | Interpretation | Type | n | Keywords | Seed Jaccard | GMM Jaccard |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | Social housing | topic | 567 | logements, sociaux, logement social, bailleurs, construction | 0.87 | 0.15 |
| 1 | Durations ages and numbers of years | mixed | 1087 | ans, cinq, dix, âge, durée | 0.79 | 0.70 |
| 2 | Appropriations and amounts of public funding | topic | 1032 | millions euros, crédits, montant, fonds, plafond | 0.73 | 0.32 |
| 3 | General debate | mixed | 4497 | sommes, sujet, car, temps, faire | 0.52 | 0.35 |
| 4 | France and international affairs | topic | 1642 | france, pays, français, étranger, monde | 0.58 | 0.30 |
| 5 | Businesses employment and labour | topic | 1709 | entreprises, salariés, emploi, travail, activité | 0.69 | 0.35 |
| 6 | Drafting legal text | procedure | 1640 | alinéa, mots, article, présenté, libellé | 0.55 | 0.50 |
| 7 | Session agenda and parliamentary rules | procedure | 1512 | discussion, séance, ordre jour, jour appelle, heures | 0.38 | 0.41 |
| 8 | Local government finance | topic | 1027 | collectivités, territoriales, locales, code général, état | 0.86 | 0.78 |
| 9 | Direct addresses and challenges | rhetoric | 1462 | avez, monsieur, évoqué, ministre, dit | 0.84 | 0.67 |
| 10 | Generic implementation language | mixed | 1043 | place, mise, mettre, œuvre, oeuvre | 0.05 | 0.11 |
| 11 | Social security and its financing | topic | 710 | sociale, sécurité, loi financement, maladie, cotisations | 0.06 | 0.16 |
| 12 | Education children and schools | topic | 972 | enfants, éducation, école, parents, élèves | 0.76 | 0.35 |
| 13 | Lists of amendment sponsors | procedure | 291 | mmes, présenté, alinéa, deromedi, lefèvre | 0.58 | 0.13 |
| 14 | Municipalities and intermunicipal bodies | topic | 826 | communes, habitants, maires, epci, élus | 0.77 | 0.67 |
| 15 | The phrase bon sens and related uses | mixed | 687 | sens, bon, aller, serait, peut | 0.06 | 0.08 |
| 16 | Legal arguments and commission opinions | mixed | 4333 | défavorable, vise, conseil, droit, avis | 0.45 | 0.23 |
| 17 | The phrase lutte contre across different policies | rhetoric | 909 | contre, lutte, terrorisme, fraude, discriminations | 0.80 | 0.46 |
| 18 | Standard tax compensation clauses | procedure | 293 | résultant, perte recettes, général impôts, taxe additionnelle, code général | 0.98 | 0.90 |
| 19 | Healthcare and medical professionals | topic | 1136 | santé, soins, médecins, professionnels, patients | 0.78 | 0.74 |
| 20 | Disability eldercare and dependence | topic | 897 | personnes, handicapées, âgées, situation handicap, domicile | 0.07 | 0.19 |
| 21 | Communist group amendment sponsorship | procedure | 546 | communiste républicain, républicain citoyen, groupe communiste, membres groupe, citoyen libellé | 0.96 | 0.36 |
| 22 | Budget deficit and public finances | topic | 621 | milliards, euros, dépenses, déficit, dette | 0.56 | 0.29 |
| 23 | Energy and electricity | topic | 723 | énergie, énergétique, renouvelables, gaz, électricité | 0.59 | 0.70 |
| 24 | Agriculture and producers | topic | 895 | produits, agriculteurs, agriculture, agricole, prix | 0.53 | 0.64 |
| 25 | European Union | topic | 715 | européenne, union, états, europe, pays | 0.61 | 0.40 |
| 26 | Requests for formal divisions | procedure | 338 | scrutin, enceinte assemblée, annoncé enceinte, public émanant, fixées article | 0.66 | 0.33 |
| 27 | Socialist group amendment sponsorship | procedure | 805 | membres groupe, groupe socialiste, mmes, présenté, apparentés | 0.93 | 0.42 |
| 28 | The phrase certain nombre | artifact | 988 | certain nombre, grand nombre, ailleurs, nombre amendements, peut | 0.83 | 0.72 |
| 29 | Territorial and overseas development | mixed | 1318 | mer, territoires, outre, développement, régions | 0.25 | 0.12 |
| 30 | Applause protests and stage cues | rhetoric | 654 | bancs, applaudissements, groupe, ump, src | 0.94 | 0.88 |
| 31 | Finance bill debate | mixed | 845 | finances, publiques, loi, rectificative, projet | 0.41 | 0.20 |

## GloVe 50

Full k means with 32 clusters.

| ID | Interpretation | Type | n | Keywords | Seed Jaccard | GMM Jaccard |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | Care families and public needs | topic | 12261 | people, children, care, families, help | 0.59 | 0.15 |
| 1 | Government and ministers | mixed | 19048 | government, minister, secretary, united, state | 0.54 | 0.29 |
| 2 | Generic debate and intentions | mixed | 8150 | think, want, going, faut, say | 0.78 | 0.35 |
| 3 | Giving the floor for an amendment | procedure | 2623 | parole, soutenir amendement, explication vote, mme, présenter amendement | 0.54 | 0.74 |
| 4 | Money taxation and numerical amounts | topic | 4473 | euros, cent, milliards, billion, millions | 0.47 | 0.19 |
| 5 | Maintaining or withdrawing amendments | procedure | 1028 | maintenu, amendement, défendu, monsieur, rectifié | 0.97 | 0.62 |
| 6 | Thanks and short requests | mixed | 949 | merci, thank, veuillez, object, monsieur | 0.96 | 0.22 |
| 7 | Yielding and requesting recorded votes | procedure | 2482 | demand, gentleman yield, chairman, recorded vote, yeas nays | 0.82 | 0.48 |
| 8 | Committee and ministerial business | mixed | 5741 | authorized meet, session senate, meet session, consent committee, commission | 0.68 | 0.43 |
| 9 | Yielding speaking time | procedure | 3507 | yield, gentleman, minutes, gentlewoman, seconds | 0.97 | 0.64 |
| 10 | Legal drafting | procedure | 4271 | article, alinéa, présenté, libellé, mots | 0.76 | 0.61 |
| 11 | Giving the floor and ministerial questions | procedure | 1747 | parole, groupe, ministre, question adressée, auteur question | 0.64 | 0.22 |
| 12 | Legislation and amendment arguments | mixed | 8377 | vise, loi, article, défavorable, commission | 0.23 | 0.59 |
| 13 | Yielding with permission to revise remarks | procedure | 4969 | yield minutes, asked given, given permission, permission revise, amendment desk | 0.88 | 0.48 |
| 14 | Broad argument in French | mixed | 16832 | peut, faut, important, défavorable, semble | 0.32 | 0.32 |
| 15 | Motions consent and reconsideration | procedure | 8055 | motion, table, consent, unanimous, legislative days | 0.55 | 0.55 |
| 16 | Brief evaluative reactions | rhetoric | 441 | belle, excellente, beau, enthousiasme, magnifique | 0.42 | 0.18 |
| 17 | Time reservations and addresses | procedure | 6059 | balance time, yield balance, reserve, time remaining, hon | 0.66 | 0.24 |
| 18 | Brief agreement and evaluation | rhetoric | 2576 | vrai, oui, voilà, bien, bon | 0.87 | 0.62 |
| 19 | Brief confirmations and inquiries | mixed | 487 | yes, parliamentary inquiry, monsieur, absolutely, sir | 0.90 | 0.30 |
| 20 | Tributes honours and remembrance | topic | 5826 | community, honor, school, service, rise today | 0.74 | 0.70 |
| 21 | Short direct addresses | mixed | 2755 | êtes, avez, oui, maintenez, conclure | 0.83 | 0.35 |
| 22 | Giving the floor to named speakers | procedure | 1357 | parole, mme, jean, pierre, réplique | 0.96 | 0.80 |
| 23 | Development services and funding | mixed | 11224 | services, développement, development, entreprises, funding | 0.44 | 0.43 |
| 24 | UK parliamentary addresses and debate | mixed | 11601 | hon, member, gentleman, friend, thank | 0.67 | 0.50 |
| 25 | Supporting amendments and other requests | mixed | 1631 | soutenir amendement, parole, présenter amendement, ask yeas, retirez amendement | 0.37 | 0.30 |
| 26 | General spoken argument | mixed | 19985 | think, going, say, want, know | 0.57 | 0.58 |
| 27 | Short lexical outliers and names | artifact | 288 | démagogie, unanimité, grotesque, courson, sourires | 0.61 | 0.14 |
| 28 | Unanimous consent and adjournment | procedure | 4001 | unanimous consent, ask unanimous, president ask, proceed, consideration | 0.36 | 0.34 |
| 29 | Putting amendments to the vote | procedure | 2643 | voix, mets, amendement, rectifié, identiques | 0.93 | 0.69 |
| 30 | Senate amendment sponsor lists | procedure | 989 | mmes, présenté, libellé, alinéa, membres groupe | 0.91 | 0.69 |
| 31 | Short denials and challenges | mixed | 889 | rien, avez, don, dit, aimez | 0.96 | 0.21 |
