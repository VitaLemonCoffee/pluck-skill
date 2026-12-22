0.3::a.
0.5::b.
evidence(c).
c :- a ; b.
query(a).
answer :- a.
query(answer).
