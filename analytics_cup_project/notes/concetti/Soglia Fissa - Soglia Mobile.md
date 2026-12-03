Nel calcolo di tau_p, abbiamo inizialmente usato una soglia FISSA (2,18s), che però non teneva in conto la differenza tra passaggi brevi e passaggi lunghi nelle uscite. 

Abbiamo quindi anche fatto un test a POSTERIORI con una soglia MOBILE (quindi diversa nel caso i passaggi fossero corti o lunghi, che danno quindi più o meno tempo al difensore per raggiungere la posizione del ricevitore)

[soglia_relativa](../../scripts/soglia_relativa.py)
