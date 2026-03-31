# Relazione tecnica dettagliata per supporto su convergenza Newton

## 1. Obiettivo del documento

Questo documento descrive in modo matematico e implementativo il solver CFD attuale, con focus sul problema di convergenza del metodo di Newton e sulla strategia necessaria per coprire sia Reynolds bassi sia Reynolds molto alti (obiettivo finale del progetto).

Scopo pratico:

1. fornire al relatore un quadro completo e verificabile;
2. separare cosa e gia corretto da cosa e critico;
3. proporre una roadmap ibrida robusta per tutto lo spettro di Reynolds.


## 2. Modello fisico continuo

Il sistema risolto e monolitico in 2D con 5 variabili conservative:

$$
\mathbf{U} =
\begin{bmatrix}
\rho \\
\rho u \\
\rho v \\
\rho E \\
\rho \tilde{\nu}
\end{bmatrix}
$$

con equazioni di Navier-Stokes comprimibili + Spalart-Allmaras (SA):

$$
\frac{\partial \mathbf{U}}{\partial t} + \nabla \cdot \mathbf{F}_c(\mathbf{U}) - \nabla \cdot \mathbf{F}_v(\mathbf{U},\nabla \mathbf{U}) = \mathbf{S}_{SA}(\mathbf{U},\nabla \mathbf{U})
$$

La pressione e chiusa con gas perfetto:

$$
p = (\gamma-1)\left(\rho E - \frac{1}{2}\rho(u^2+v^2)\right)
$$

Nel codice viene applicato un floor numerico su $p$ per evitare stati non fisici in fase Newton.


## 3. Discretizzazione numerica

### 3.1 Spazio FEM

Discretizzazione FEM Lagrangiana lineare ($Q_1$) su triangolazione 2D, sistema a 5 componenti.

Riferimento implementativo:

1. [src/CFD_LifeX.cpp](src/CFD_LifeX.cpp#L90)
2. [src/CFD_LifeX.hpp](src/CFD_LifeX.hpp#L26)

### 3.2 Tempo

Schema implicito di primo ordine (Euler implicito):

$$
\mathbf{R}(\mathbf{U}^{n+1}) = \frac{\mathbf{U}^{n+1}-\mathbf{U}^{n}}{\Delta t} + \mathbf{N}(\mathbf{U}^{n+1}) = 0
$$

dove $\mathbf{N}$ contiene termini convettivi, viscosi, SA e contributi di bordo.

### 3.3 Stabilizzazione

Nel residuo sono presenti:

1. viscosita artificiale shock-capturing;
2. termine SUPG per la sola equazione SA;
3. positivity checks in line-search per densita, energia e variabile SA.


## 4. Condizioni al contorno e stato di freestream

Boundary principali:

1. wall (airfoil) con trattamento viscous/wall;
2. farfield con flusso numerico tipo LLF congelato nel Jacobiano analitico convettivo.

Stato di freestream calcolato da parametri ISA + Reynolds/Mach impostati a runtime.

Riferimenti:

1. [src/CFD_LifeX.cpp](src/CFD_LifeX.cpp#L770)
2. [src/CFD_LifeX.cpp](src/CFD_LifeX.cpp#L1248)


## 5. Struttura del residuo discreto

Nel codice il residuo locale include:

1. contributi convettivi NS;
2. contributi viscosi NS (stress + calore);
3. equazione SA completa (produzione, distruzione, diffusione, termine cross-diffusion, SUPG);
4. contributi da faccia al bordo (wall/farfield).

Riferimenti:

1. [src/CFD_LifeX.cpp](src/CFD_LifeX.cpp#L529)
2. [src/CFD_LifeX.cpp](src/CFD_LifeX.cpp#L639)


## 6. Jacobiano: quattro modalita disponibili

Il solver supporta:

1. forward FD;
2. centered FD;
3. analytic (convettivo analitico + remainder FD);
4. analytic_ad (convettivo analitico + remainder AD Sacado).

Riferimenti:

1. [src/CFD_LifeX.cpp](src/CFD_LifeX.cpp#L879)
2. [src/main.cpp](src/main.cpp#L95)

### 6.1 Forma mista analytic

La forma effettiva usata e:

$$
J = J_{conv,analytic} + J_{remainder,FD}
$$

con block convettivo analitico su variabili conservative NS e massa implicita.

### 6.2 Forma mista analytic_ad

In modalita AD:

$$
J = J_{conv,analytic} + J_{remainder,AD}
$$

dove $J_{remainder,AD}$ deriva automaticamente (Sacado) i termini viscosi + SA del residuo locale.

Riferimenti:

1. [src/CFD_LifeX.cpp](src/CFD_LifeX.cpp#L1265)
2. [src/CFD_LifeX_Sacado.cpp](src/CFD_LifeX_Sacado.cpp#L22)


## 7. Metodo di Newton implementato

Per ogni time-step fisico:

1. si assembla il residuo iniziale $R_0$;
2. per iterazione $k$ si assembla $J_k$;
3. si risolve linearmente

$$
J_k\,\delta U_k = -R(U_k)
$$

4. si applica line-search backtracking su

$$
U_{k+1} = U_k + \omega\,\delta U_k
$$

5. si accetta il passo se il residuo diminuisce.

Riferimento:

1. [src/CFD_LifeX.cpp](src/CFD_LifeX.cpp#L1540)

### 7.1 Criteri di convergenza

Il Newton step e convergente se almeno uno dei criteri e soddisfatto:

$$
\frac{\|R_k\|_2}{\|R_0\|_2} < \text{tol}_{rel}
\quad\text{oppure}\quad
\|R_k\|_2 < \text{tol}_{abs}
$$

Riferimento:

1. [src/CFD_LifeX.cpp](src/CFD_LifeX.cpp#L1818)

### 7.2 Diagnostica direzione di Newton

Il codice stampa il prodotto scalare:

$$
\delta U \cdot R
$$

che dovrebbe essere negativo per una direzione di discesa locale del residuo quadratico.

Riferimento:

1. [src/CFD_LifeX.cpp](src/CFD_LifeX.cpp#L1670)


## 8. Analisi del comportamento osservato nel test Re=100

Dal log del caso low-Re:

1. il Jacobiano misto analytic_ad viene assemblato correttamente;
2. molte iterazioni Newton riducono poco il residuo relativo;
3. compaiono direzioni non-descent e line-search con $\omega$ molto piccoli;
4. diversi step fisici non convergono entro max iter e vengono avanzati con warning.

Riferimento log:

1. [run_live_13636.login01.log](run_live_13636.login01.log)


## 9. Punti matematici critici gia identificati

### 9.1 Non linearita molto rigida su energia

Il componente dominante del residuo e spesso $\rho E$, segnale tipico di stiff coupling termo-viscoso in comprimibile ad alto gradiente.

### 9.2 Clipping non differenziabile nel ramo AD

Nel kernel AD sono presenti truncation hard (es. floor su $\rho$, floor su $p$, clamp su $\tilde{\nu}$).

Quando il punto di lavoro attraversa la soglia, la derivata locale puo diventare incoerente o quasi nulla, degradando la qualita del Jacobiano per Newton.

Riferimenti:

1. [src/CFD_LifeX_Sacado.cpp](src/CFD_LifeX_Sacado.cpp#L63)
2. [src/CFD_LifeX_Sacado.cpp](src/CFD_LifeX_Sacado.cpp#L79)
3. [src/CFD_LifeX_Sacado.cpp](src/CFD_LifeX_Sacado.cpp#L103)

### 9.3 Policy temporale permissiva

Quando Newton non converge, il codice procede comunque al time-step successivo con warning. Questo e utile per robustezza operativa, ma puo accumulare errore nonlineare e peggiorare la traiettoria.

Riferimento:

1. [src/CFD_LifeX.cpp](src/CFD_LifeX.cpp#L1910)

### 9.4 SA a basso Reynolds

Per Re molto bassi il codice imposta $\tilde{\nu}_{\infty}=0$ (laminarizzazione operativa). Questo riduce stiff SA ma cambia il regime fisico del test e rende il benchmark low-Re diverso dal caso high-Re target.

Riferimento:

1. [src/CFD_LifeX.cpp](src/CFD_LifeX.cpp#L793)


## 10. Mesh: ruolo nella convergenza Newton

Dati disponibili dal run:

1. nodi: 139076;
2. elementi: 138793;
3. patch: airfoil, farfield.

Il Jacobiano nonlineare e sensibile a:

1. anisotropia celle vicino al wall;
2. gradiente di dimensione tra boundary layer e farfield;
3. qualita geometrica minima (skewness, jacobiano locale, aspect ratio).

### 10.1 Sezione per immagine mesh (da inserire manualmente)

Inserire qui il render della mesh (vista globale + zoom near-wall).

Template suggerito:

1. Figura A: mesh completa dominio;
2. Figura B: dettaglio leading edge;
3. Figura C: dettaglio trailing edge;
4. Figura D: primo layer al wall e stretching ratio.


## 11. Perche serve un approccio ibrido low Re + high Re

Obiettivo finale: Reynolds molto alti.

Problema: le strategie robuste low-Re (forte damping, SA quasi spenta, residual-only reduction) non bastano da sole a garantire accuratezza e convergenza rapida in regime high-Re con strati limite piu rigidi.

Serve quindi un approccio ibrido su due assi:

1. ibrido fisico (laminare/transitorio verso turbolento);
2. ibrido numerico (Jacobian, line-search, continuation, coupling NS-SA).


## 12. Strategia ibrida proposta (da discutere col relatore)

### 12.1 Continuation multi-stage

Per ogni caso target high-Re:

1. Stage A: start robusto a Re ridotto o viscosita aumentata;
2. Stage B: ramp progressivo verso Re target;
3. Stage C: finalizzazione su Re target con Newton piu aggressivo.

Formalmente, introdurre parametro di continuation $\lambda \in [0,1]$:

$$
\mu(\lambda) = (1-\lambda)\mu_{start} + \lambda\mu_{target}
$$

oppure continuation su Re equivalente.

### 12.2 Jacobian hybrid adaptivo

Uso dinamico di:

1. analytic_ad quando il rate di riduzione e buono;
2. fallback a remainder centered FD quando compaiono troppi non-descent consecutivi;
3. eventuale step di refresh Jacobiano ogni N iterazioni quando la linearizzazione degrada.

### 12.3 Globalizzazione Newton piu forte

Sostituire criterio di accettazione "qualunque riduzione" con Armijo controllato:

$$
\|R(U + \omega\delta U)\|_2 \le (1-c\omega)\|R(U)\|_2
$$

con $c$ piccolo (esempio $10^{-4}$) e fallback trust-region quando fallisce ripetutamente.

### 12.4 Coupling NS-SA progressivo

Usare modalità segregata solo in warm-up e poi ripristinare monolitico quando il residuo entra in banda stabile.

### 12.5 Smooth floors differenziabili nel ramo AD

Sostituire i clamp hard con funzioni regolarizzate tipo:

$$
x_{safe} = \frac{1}{2}\left(x + \sqrt{x^2 + \epsilon^2}\right)
$$

cosi il Jacobiano resta coerente e continuo.


## 13. Piano sperimentale minimo da proporre al relatore

### 13.1 Matrice test

Per ciascun Re in {100, 1000, 5000, 20000, 100000+} valutare:

1. modalita Jacobiano: forward, centered, analytic, analytic_ad;
2. con/without continuation su viscosita/Re;
3. con/without segregated warm-up;
4. con/without Armijo forte.

### 13.2 Metriche quantitative

Registrare automaticamente:

1. numero medio Newton iter/time-step;
2. percentuale time-step non convergenti;
3. conteggio non-descent directions;
4. omega medio line-search;
5. residui per componente (rho, rho_u, rho_v, rho_E, rho_nu~);
6. tempo CPU per step e totale.

### 13.3 Criterio di successo

Una configurazione e promossa se:

1. > 95% step convergono senza warning;
2. residuo relativo Newton medio per step raggiunge target;
3. coefficienti aerodinamici stabilizzano senza drift numerico.


## 14. Stato implementativo attuale (sintesi)

Gia presenti:

1. Jacobiano convettivo analitico;
2. fallback remainder FD forward/centered;
3. remainder AD Sacado (analytic_ad);
4. diagnostica Newton ricca (dir derivative, residual breakdown, warning policy).

Ancora da consolidare per high-Re robusto:

1. globalizzazione Newton piu rigorosa;
2. regolarizzazione differenziabile nel ramo AD;
3. continuation automatica su viscosita/Re;
4. policy time-step meno permissiva in modalita strict;
5. validazione sistematica mesh-sensitivity + convergence map.


## 15. Allegati consigliati per il relatore

Da inviare insieme a questo documento:

1. log completo run low-Re (gia disponibile);
2. estratto log high-Re di confronto;
3. tabella comparativa metriche Newton per schema Jacobiano;
4. render mesh globale + near-wall (da inserire manualmente);
5. grafico evoluzione CL/CD e residui per componente.


## 16. Conclusione operativa

Il codice e gia su una base corretta e avanzata (schema monolitico, Jacobiano ibrido, AD remainder), ma per arrivare a Reynolds molto alti in modo affidabile serve passare da una robustezza "best effort" a una robustezza "globally controlled" con:

1. continuation fisico-numerica;
2. globalizzazione Newton piu forte;
3. Jacobiano AD regolarizzato e adattivo;
4. protocollo sperimentale rigoroso guidato da metriche.

Questa e la richiesta principale di supporto metodologico da discutere con il relatore.
