# Stato controllo Newton - 2026-04-04

## Run diagnostici attivi

1. 13988.login01: forward, eps=1e-5, segregated=0, debug=1
2. 13989.login01: centered, eps=1e-5, segregated=0, debug=1
3. 13990.login01: forward, eps=1e-5, segregated=1, debug=1
4. 13991.login01: forward, eps=1e-6, segregated=0, debug=1

## Evidenze quantitative gia raccolte (job 13988)

Step fisico 1:

1. R0 = 4.95216e+06
2. linear residual rel (Newton 1) = 1.63948e-14
3. linear residual rel (Newton 2) = 8.54115e-15
4. riduzione residuo dopo Newton 1: |R|/|R0| = 0.989442 (riduzione minima)
5. line-search failure a Newton 2
6. residuo dominante: rho_E (L2 = 7.13111e+06)

Interpretazione tecnica provvisoria:

1. il solve lineare diretto e accurato (residuo lineare molto basso)
2. la criticita e nel problema nonlineare/globalizzazione e nello scaling componenti
3. forte sbilanciamento del residuo su energia

## Prossimo step automatico

Al completamento dei job 13989/13990/13991, confrontare per Step 1:

1. linear residual rel
2. |R|/|R0| dopo Newton 1
3. numero line-search failure
4. L2 per componente residuo (focus rho_E)
5. tempo walltime per step

Decisione attesa:

1. se centered migliora sensibilmente -> rumore Jacobiano FD forward
2. se segregated migliora -> coupling NS-SA contribuisce a nonlinearity stiffness
3. se eps=1e-6 peggiora -> sensitivita numerica al passo FD

## Snapshot intermedio (manuale)

Confronto parziale sui log correnti:

1. job 13989 (centered) mostra riduzione migliore su Step 1:
	1. Newton 1: |R|/|R0| = 0.965984
	2. Newton 2: |R|/|R0| = 0.927609
2. job 13988 (forward base) su Step 1 era a |R|/|R0| = 0.989442 e failure di line-search al Newton 2.
3. job 13990 (forward + segregated=1) non mostra miglioramento netto nelle prime iterazioni; inoltre la diagnostica riporta "cross-coupling entries zeroed = 0" nel primo passaggio osservato.
4. job 13991 (forward, eps=1e-6) resta vicino al comportamento del forward base e mostra line-search failure su Step 1.

Indicazione provvisoria:

1. il centered e al momento il candidato migliore per qualita della linearizzazione nonlineare;
2. il solve lineare resta accurato in tutti i casi (residui lineari relativi molto bassi, ordine 1e-14);
3. persiste dominanza della componente rho_E nel residuo.

## Fase 4 avviata

Nuovi job inviati per i test simmetrici alpha=0:

1. 14004.login01: alpha=0, viscoso standard (Re target 2000), output diag_alpha0_viscous_re2000
2. 14005.login01: alpha=0, mu_inf=0 (inviscido), output diag_alpha0_inviscid_mu0

Entrambi sono stati accettati in coda PBS.
