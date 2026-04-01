# Relazione tecnica estesa su formulazione matematica, FEM e convergenza Newton

## 1. Obiettivo del documento

Questo documento ricostruisce in modo matematico e implementativo il solver CFD presente nella repo, con focus su:

1. formulazione continua (Navier-Stokes comprimibile + Spalart-Allmaras);
2. formulazione debole (weak form) effettivamente discretizzata;
3. discretizzazione FEM spazio-temporale e contributi di bordo;
4. struttura del Jacobiano (FD, analitico, AD Sacado, misto);
5. metodo di Newton con line-search e vincoli di positivita;
6. implicazioni sulla convergenza ai diversi Reynolds.

L'obiettivo pratico e avere una base rigorosa da discutere con il relatore, agganciata al codice e non solo teorica.

## 2. Modello fisico continuo

### 2.1 Variabili conservative

Il sistema monolitico 2D usa 5 incognite conservative:

$$
\mathbf U =
\begin{bmatrix}
\rho \\
\rho u \\
\rho v \\
\rho E \\
\rho \tilde\nu
\end{bmatrix}
$$

dove $\tilde\nu$ e la variabile del modello SA.

### 2.2 Equazioni in forma forte

La forma continua sintetica e:

$$
\frac{\partial \mathbf U}{\partial t}
+ \nabla \cdot \mathbf F_c(\mathbf U)
- \nabla \cdot \mathbf F_v(\mathbf U,\nabla \mathbf U)
= \mathbf S_{SA}(\mathbf U,\nabla \mathbf U)
$$

con chiusura di gas perfetto:

$$
p = (\gamma-1)\left(\rho E - \frac{1}{2}\rho(u^2+v^2)\right),
\qquad \gamma = 1.4.
$$

Nel codice sono presenti floor numerici (su $\rho$, $p$, $\tilde\nu$) per robustezza Newton.

### 2.3 Flussi convettivi NS (prime 4 equazioni)

Definendo $U_{NS}=[\rho,\rho u,\rho v,\rho E]^T$:

$$
\mathbf F_c^x(U_{NS}) =
\begin{bmatrix}
\rho u \\
\rho u^2 + p \\
\rho uv \\
(\rho E + p)u
\end{bmatrix},
\qquad
\mathbf F_c^y(U_{NS}) =
\begin{bmatrix}
\rho v \\
\rho uv \\
\rho v^2 + p \\
(\rho E + p)v
\end{bmatrix}.
$$

### 2.4 Flussi viscosi NS

Con

$$
\nabla\cdot \mathbf u = \frac{\partial u}{\partial x}+\frac{\partial v}{\partial y},
$$

si usano gli sforzi viscosi

$$
\tau_{xx}=\mu_{eff}\left(2\frac{\partial u}{\partial x}-\frac{2}{3}\nabla\cdot\mathbf u\right),
\quad
\tau_{yy}=\mu_{eff}\left(2\frac{\partial v}{\partial y}-\frac{2}{3}\nabla\cdot\mathbf u\right),
\quad
\tau_{xy}=\mu_{eff}\left(\frac{\partial u}{\partial y}+\frac{\partial v}{\partial x}\right).
$$

La viscosita efficace e:

$$
\mu_{eff}=\mu_{lam}+\mu_t+\mu_{num},
\qquad
\mu_t=\rho\tilde\nu f_{v1},
\qquad
\mu_{num}=c_{art}\,\rho\,|\mathbf u|\,h_K.
$$

Il flusso viscoso energetico include conduzione termica:

$$
\mathbf q = -k_{eff}\nabla T,
\qquad
k_{eff}=c_p\left(\frac{\mu_{lam}}{Pr}+\frac{\mu_t}{Pr_t}\right).
$$

### 2.5 Equazione SA (forma usata nel residuo)

Nel solver la quinta equazione e trattata in variabile conservativa $\rho\tilde\nu$ con:

1. trasporto convettivo;
2. diffusione con coefficiente $(\nu_{lam}+\tilde\nu)/\sigma$;
3. sorgente $S_{SA}=P-D+CD$ (produzione, distruzione, cross-diffusion);
4. stabilizzazione SUPG dedicata alla SA.

Strutturalmente:

$$
\partial_t(\rho\tilde\nu)+\nabla\cdot(\rho\tilde\nu\,\mathbf u)
-\nabla\cdot\left(\rho\,\frac{\nu_{lam}+\tilde\nu}{\sigma}\nabla\tilde\nu\right)
=\rho\,(P-D+CD).
$$

## 3. Formulazione debole (weak formulation)

Sia $\Omega\subset\mathbb R^2$ il dominio, con bordo $\Gamma=\Gamma_w\cup\Gamma_{ff}$ (wall e farfield).

Per ciascuna componente $m=1,\dots,5$, con funzione test $w_m$:

$$
\int_\Omega w_m\,\partial_t U_m\,d\Omega
+\int_\Omega \nabla w_m\cdot \mathbf F_{c,m}(\mathbf U)\,d\Omega
-\int_\Omega \nabla w_m\cdot \mathbf F_{v,m}(\mathbf U,\nabla\mathbf U)\,d\Omega
-\int_\Gamma w_m\,\widehat F_m\,d\Gamma
+\int_\Omega w_m\,S_m\,d\Omega
=0.
$$

Nel codice la parte convettiva e in forma classica Galerkin (integrale di volume con gradiente della test), mentre il bordo e trattato con flussi numerici/trazioni coerenti con il tipo di boundary.

## 4. Spazio FEM e discretizzazione temporale

### 4.1 Spazio discreto

Si usa un elemento lagrangiano lineare vettoriale (5 componenti):

$$
V_h = [Q_1(\mathcal T_h)]^5,
$$

su triangolazione 2D importata da Gmsh.

L'approssimazione e

$$
\mathbf U_h(x,t)=\sum_{j=1}^{N_{dof}} \mathbf U_j(t)\,\varphi_j(x).
$$

### 4.2 Backward Euler implicito

Per ogni time-step fisico $t^n\to t^{n+1}$:

$$
\mathbf R(\mathbf U^{n+1})
=\frac{\mathbf M}{\Delta t}(\mathbf U^{n+1}-\mathbf U^n)
+\mathbf N(\mathbf U^{n+1})=0.
$$

Questa struttura e esplicitamente visibile nel codice in:

1. contributo di massa $(U-U_{old})/\Delta t$ nel residuo;
2. blocco implicito $\mathbf M/\Delta t$ nel Jacobiano analitico.

### 4.3 Rampa di freestream (continuation temporale)

Il farfield e rampato con fattore

$$
\alpha_{ramp}(t)=\min\left(1,\frac{t}{t_{ramp}}\right),
$$

che scala velocita e variabile SA in ingresso.

Questo agisce come continuation fisico-numerica per mitigare transitori violenti nelle prime iterazioni Newton.

## 5. Contributi di bordo implementati

### 5.1 Parete (wall)

Per le equazioni di quantita di moto si integra trazione pressione + viscosa:

$$
\mathbf t = (-p\mathbf I + \boldsymbol\tau)\mathbf n.
$$

Per SA al wall e presente un termine penalizzante forte su $\rho\tilde\nu$ per imporre comportamento near-wall stabile.

### 5.2 Farfield

Per le prime 4 equazioni conservative e usato un flusso numerico LLF/Rusanov:

$$
\widehat{\mathbf F}_{ff}
=\frac{1}{2}(\mathbf F(U_i)\cdot\mathbf n + \mathbf F(U_e)\cdot\mathbf n)
-\frac{1}{2}\lambda\,(U_e-U_i),
$$

con

$$
\lambda = |V_n| + a.
$$

Per SA viene usata forma analoga su variabile turbolenta convettiva.

## 6. Stabilizzazione numerica

### 6.1 Artificial viscosity

Contribuisce in $\mu_{eff}$ come

$$
\mu_{num}=c_{art}\rho|\mathbf u|h_K,
$$

con ruolo shock-capturing e smorzamento di oscillazioni ad alto gradiente.

### 6.2 SUPG sulla SA

Il termine SUPG implementato e del tipo:

$$
-\int_{\Omega_K} c_{supg}\,\tau_{SA}
(\mathbf u\cdot\nabla w)
R_{SA}(\mathbf U_h)\,d\Omega,
$$

con

$$
\tau_{SA}=\frac{1}{2|\mathbf u|/h_K + 4D/h_K^2},
\qquad
D=\frac{\nu_{lam}+\tilde\nu}{\sigma}.
$$

## 7. Jacobiano: formulazioni disponibili

Il solver supporta 4 strategie:

1. `forward`: differenze finite in avanti su residuo completo;
2. `centered`: differenze finite centrate su residuo completo;
3. `analytic`: Jacobiano convettivo analitico + remainder FD;
4. `analytic_ad`: Jacobiano convettivo analitico + remainder AD (Sacado).

### 7.1 FD globale

Per ciascun dof $j$:

Forward:

$$
J_{ij}\approx\frac{R_i(U+\varepsilon e_j)-R_i(U)}{\varepsilon}.
$$

Centered:

$$
J_{ij}\approx\frac{R_i(U+\varepsilon e_j)-R_i(U-\varepsilon e_j)}{2\varepsilon}.
$$

### 7.2 Split analitico-misto

Nelle modalita analitiche:

$$
J = J_{conv,analytic} + J_{remainder},
$$

dove:

1. $J_{conv,analytic}$ include massa implicita e blocco convettivo NS (volume + contributi bordo lineari);
2. $J_{remainder}$ e:
   1. FD su termini viscosi+SA (`analytic`);
   2. AD Sacado sugli stessi termini (`analytic_ad`).

Questa decomposizione evita double-counting ed e coerente con la struttura del residuo.

### 7.3 Jacobiano convettivo analitico

Sono derivati in forma chiusa i tensori:

$$
A = \frac{\partial F^x}{\partial U},
\qquad
B = \frac{\partial F^y}{\partial U},
$$

con linearizzazione locale della pressione (incluso comportamento con pressure floor attivo/disattivo).

## 8. Newton nonlineare e globalizzazione

A ogni step temporale si risolve:

$$
J(U^k)\,\delta U^k = -R(U^k),
\qquad
U^{k+1}=U^k+\omega\,\delta U^k.
$$

### 8.1 Line-search backtracking

Il codice applica backtracking su $\omega$ con criterio di accettazione basato su riduzione del residuo:

$$
\|R(U^k+\omega\delta U^k)\|_2 < \|R(U^k)\|_2.
$$

Se la direzione non e descent ($\delta U\cdot R\ge 0$), la ricerca parte da $\omega$ molto piccolo.

### 8.2 Vincoli di positivita

Ogni trial step viene validato imponendo:

1. $\rho \ge \rho_{min}$;
2. $\rho E \ge \rho E_{min}(\rho,\rho u,\rho v,p_{min})$;
3. $\rho\tilde\nu \ge 0$.

Se violati, lo step viene rigettato e si dimezza $\omega$.

### 8.3 Criteri di convergenza

Convergenza Newton se:

$$
\frac{\|R_k\|_2}{\|R_0\|_2} < tol_{rel}
\quad\text{oppure}\quad
\|R_k\|_2 < tol_{abs}.
$$

## 9. Forze aerodinamiche e coefficienti

La trazione al wall e:

$$
\mathbf t = (-p\mathbf I+\boldsymbol\tau)\mathbf n,
$$

la forza sull'airfoil e l'opposto della trazione integrata:

$$
\mathbf F = -\int_{\Gamma_w} \mathbf t\,d\Gamma.
$$

Con angolo d'attacco $\alpha$:

$$
L = -F_x\sin\alpha + F_y\cos\alpha,
\qquad
D = F_x\cos\alpha + F_y\sin\alpha.
$$

Coefficienti:

$$
C_L = \frac{L}{q_\infty c_{ref}},
\qquad
C_D = \frac{D}{q_\infty c_{ref}},
\qquad
q_\infty=\frac{1}{2}\rho_\infty V_\infty^2.
$$

## 10. Punti critici matematico-numerici osservati

### 10.1 Non linearita termo-viscosa (equazione energia)

La componente $\rho E$ domina spesso il residuo: comportamento tipico di stiff coupling tra convettivo, viscoso e conduzione.

### 10.2 Clamp non differenziabili

In AD (Sacado) sono presenti clamp/floor hard. Attraversando le soglie, la derivata locale puo diventare poco coerente con il comportamento reale del residuo, degradando Newton.

### 10.3 Policy permissiva sul time-step

Se Newton non converge, lo step puo avanzare con warning (e rollback in alcuni casi). Robusto operativamente, ma puo accumulare errore nonlineare.

### 10.4 SA a Reynolds basso

Per Reynolds molto bassi, $\tilde\nu_\infty$ viene forzata a 0: utile per robustezza, ma altera il regime fisico rispetto al target high-Re turbolento.

## 11. Mesh e impatto sulla convergenza

La convergenza Newton e sensibile a:

1. qualita near-wall (aspect ratio e skewness);
2. gradiente di dimensione tra boundary layer e farfield;
3. anisotropia estrema che peggiora condizionamento del Jacobiano.

Template immagine mesh da inserire:

1. Figura A: mesh completa dominio;
2. Figura B: dettaglio leading edge;
3. Figura C: dettaglio trailing edge;
4. Figura D: primo layer al wall e stretching ratio.

## 12. Strategia ibrida proposta (low-Re -> high-Re)

### 12.1 Continuation su viscosita/Re

Per target high-Re, introdurre continuation:

$$
\mu(\lambda)=(1-\lambda)\mu_{start}+\lambda\mu_{target},
\qquad \lambda\in[0,1].
$$

### 12.2 Jacobiano ibrido adattivo

1. usare `analytic_ad` in regime regolare;
2. fallback a remainder FD centered quando compaiono molte non-descent directions;
3. refresh Jacobiano periodico se la linearizzazione degrada.

### 12.3 Globalizzazione Newton piu forte

Passare da "any reduction" a Armijo esplicito:

$$
\|R(U+\omega\delta U)\|_2\le (1-c\omega)\|R(U)\|_2,
\qquad c\approx 10^{-4}.
$$

### 12.4 Regolarizzazioni smooth per AD

Sostituire clamp hard con funzioni differenziabili, ad esempio:

$$
x_{safe}=\frac{1}{2}\left(x+\sqrt{x^2+\varepsilon^2}\right).
$$

## 13. Piano sperimentale minimo

### 13.1 Matrice test

Per Re in $\{100,1000,5000,20000,100000+\}$ confrontare:

1. `forward`, `centered`, `analytic`, `analytic_ad`;
2. con/senza continuation;
3. con/senza warm-up segregato;
4. con/senza Armijo forte.

### 13.2 Metriche da registrare

1. Newton iter medi per step;
2. percentuale step non convergenti;
3. conteggio direzioni non-descent;
4. $\omega$ medio line-search;
5. residui per componente $(\rho,\rho u,\rho v,\rho E,\rho\tilde\nu)$;
6. costo CPU per step e totale.

### 13.3 Criterio di successo

Una configurazione e promossa se:

1. oltre il 95% degli step converge senza warning;
2. i residui raggiungono le tolleranze target;
3. $C_L$ e $C_D$ si stabilizzano senza drift numerico.

## 14. Stato implementativo attuale (sintesi)

Gia disponibili nel codice:

1. FEM monolitico 5 variabili conservative;
2. residuo completo NS+SA con contributi di bordo;
3. Jacobiano FD globale (forward/centered);
4. Jacobiano misto analitico + FD remainder;
5. Jacobiano misto analitico + AD remainder (Sacado);
6. Newton con backtracking, diagnostica e positivity checks.

Da consolidare per high-Re robusto:

1. globalizzazione piu rigorosa (Armijo/trust-region);
2. regolarizzazione smooth dei floor nel ramo AD;
3. continuation automatica su Re/viscosita;
4. protocollo sistematico mesh-sensitivity + convergence map.

## 15. Conclusione operativa

La base numerica e gia avanzata e coerente con una formulazione FEM monolitica nonlineare. Il collo di bottiglia non e la mancanza di modello, ma la globalizzazione della risoluzione nonlineare in regimi stiff.

Per passare da robustezza "best effort" a robustezza "controllata" su Reynolds elevati, la direzione corretta e:

1. continuation fisico-numerica;
2. Jacobiano ibrido adattivo ben monitorato;
3. Newton con criteri di accettazione piu forti;
4. smoothing differenziabile nei punti non regolari.
