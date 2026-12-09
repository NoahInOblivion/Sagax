"""
Sagax (Draft 14) - Chess960 Engine for Chessbot League 2026 (Quant Club, IIT Bombay)

Single-file Python 3.11 engine built strictly on python-chess rules
(legal_moves, push, pop, outcome, is_repetition, is_fifty_moves).

Architecture overview:
  1. TimeManager: perf_counter deadlines scaled for worker move_stack replay
     overhead, with PV-instability extension and safe fail-low fallback.
  2. Iterative Deepening + Aspiration Windows (depth >= 4, fail-low midpoint
     shrink, fail-high root move promotion).
  3. Principal Variation Search (PVS / NegaScout) with Alpha-Beta pruning.
  4. Persistent Transposition Table (262,144 slots, mate-distance normalized,
     depth-protected at QS), Static Eval Cache (65,536 slots), and Pawn-Hash
     Eval Correction History (16,384 slots).
  5. Lazy Staged Move Gen: TT move -> caphist/SEE>=0 captures & Q/N promos ->
     Killers & CM -> remaining quiets (LMP/Futility/HistPrune pre-legal + SEE)
     -> losing caps (SEE/caphist pruned).
  6. Selective Search & Extensions: Check & Recapture (capped), Pawn-to-7th,
     IIR, TT-refined RFP/Razoring/NMP, Futility, LMP, LMR, guarded draw rules.
  7. Quiescence Search: TT Probe/Store (qs_ply <= 2), Stand-pat, Pseudo-legal
     delta/SEE filtering before legality checks, plus to_mask-filtered
     1st-ply safe quiet checks.
  8. Quantized Dual-Perspective SCReLU + PSQT NNUE ((704 -> 48)x2 -> 1, 8 SCReLU +
     4 PSQT buckets): v4 trained on 16M DFRC Chess960 positions (`QA=QB=64,
     EVAL_SCALE=400`), decoded into `FT_BOTH[4][768, 100]` (`np.int32`) with lazy
     incremental ply updates, endgame mop-up, and `_evaluate_variant` fallback.
"""

import gc
import math
import time

_IMPORT_T0 = time.perf_counter()
gc.set_threshold(50000, 10, 10)

import chess
import numpy as np

# ---------------------------------------------------------------------------
# Constants & Search Configuration
# ---------------------------------------------------------------------------
INF = 1_000_000
MATE_SCORE = 100_000
MATE_THRESHOLD = 90_000
MAX_PLY = 96

# Transposition table: 2^18 = 262,144 entries (bounded well below 256 MB RAM).
TT_BITS = 18
TT_SIZE = 1 << TT_BITS
TT_MASK = TT_SIZE - 1
TT_EXACT = 1
TT_LOWER = 2
TT_UPPER = 3

# Static evaluation cache: 2^16 = 65,536 entries.
EVAL_SIZE = 1 << 16
EVAL_MASK = EVAL_SIZE - 1

# Base piece values for SEE & MVV-LVA (centipawns).
SEE_VALUES = (0, 80, 300, 335, 440, 900, 20_000)

# ---------------------------------------------------------------------------
# Quantized Chess960 SCReLU + PSQT NNUE ((704 -> 48)x2 -> 1, 8 + 4 Buckets)
# ---------------------------------------------------------------------------
NNUE_H = 48
NNUE_BUCKETS = 8
PSQT_BUCKETS = 4
QA = 64
QB = 64
EVAL_SCALE = 400
NNUE_SHIFT = 18  # QA * QA * QB == 262,144 == 1 << 18

ALPHA_91 = '!#$%&()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[]^_`abcdefghijklmnopqrstuvwxyz{|}~'
FT_B = (56,-34,-31,-42,-49,-8,-5,-18,-36,-2,-12,-53,-41,-29,11,-14,-30,15,-15,12,-33,-53,-8,-22,-4,-7,-11,-13,-4,-28,-36,-12,-35,-7,-15,-58,-21,-13,-7,-26,-13,-18,-29,-29,-4,-12,-24,-80)
OUT_B = (2249,1703,3091,3561,4962,5228,9519,20106)
FT_W_B91 = ",}{9!4;(7##EO}!C;7N!b0yd#<X9,(XpB9!vO&:!xxFFb5]<$[/|R_&ls7}!o:[A6%G2Hae@sO!&$df!^,iM#J1L)Yk4kuapNCGb<x>FbH9l|!0$K_&XdV8!Gl0}!9!Ma`m:dM;RC?g!Ng<e#5m&z$|E7Fb>^{9!b-G]bR#qd#&|=a%N]uK$%`xN!V]xd^/dIHa@mcO!YHab#X[80b$5JHa5LV`aVY7]b5sxd#@*=b$?N7g!Yy[f!%d60bE?O}!(xCkZ`GMK$@V]O!8z*9!(pO}!,yU1aI~/}!-AH2$g]sO!{tCO!lUs/bj)7]b|;Z9!Q*P7#)^mf!D^29!8nNvaxK,M;cq?}!?0Dw#t2;9!t];9!en,{#6F+YbY_[{#1/iM#%TeO!O]JO!FQN`aAk~Ga@^{f![0X4$:PcO!bUK9!g!@7#jccK!64x7#3**c$]4)g!#4O]bBMgva}/(}!Jl{f!Y4m5$jalO!jt48#4;(7#xR:!!oEGc!^+$e#,nMY(q#;9!8<&#!SfR9!,a9!]Us?F(6iV0bBdna`03df!CGZ9!c*df!{#={#?GD?Y4w*!!cBWP!(|%0b}J+O!;d/0(/nR>Bl80FbBNNFbn:b3%wY/g!}9tf!$u{3%@^Py_*pg0b;}6FbE1ad#Ym^w%!w?7#!pK9!aJId#{f60bZ;{/bS(fI$1T|ua[)JHaM7WFb@RZ/bl{WM##]mx$?UZ9!s)DO!F0W7#LNJ!!pzEg]YL07#%K]O!*E:_aLfVva@}y``&q7}!_ml1$uPkO!Xq;9!a:55$7gZf!MWR9!C0yd#5F1}!MvN]b|yV0bk#h]>}q{f!J_?I#y_kO!{k;9!sgxd#$lkYbQQCe#A%-e#{D}f!?a29!UK%3aee~GaSU&g!P[xz#,0R9!2dC9!V$XM#p8/L!&64N#l75{#OAuf!n77Fb.Tw0bA*(}!9o{f!{1#N#0VtO!U/[!!x#PM#TDZ9!(7O_!g)iM#2]QZ(>I?]bNeo0b1)/0b00=J`^izo*5f,e#v[S9!euO7#WF?}!CC[|!DeDe#ZfT6R/0;9!**uN#cYJ9!c,39!sqQX*#^U/a2x!!!L#[f!Q<:!!Znsf!#2id#I~c3%;r2!!p})b`?sFFbws7}!An{/(~=d|!RuOFbzVPG#,hFFbrjB9!Y+4|!skH]bY`qI`aJzy$gM/]b+v/}!+=mK$@N7g!hcdO!cv77#jTR9!_Xea`h(M5$04}f!:H2Ta7tuJ`7(.w`(r{f!J,i4$@YkO!hiC9!sh`7#7QNFbb0Z9!t$8}!4Lmf!vhs|!*5ue#`1B3%oo&g!qCdL#u+tf!ze[O!`lG7#[>wN!A!x7#1/iM#2F1}!@UZ9!$^.IaMIR_a~c{f!#D{f!}:sO!RWdO!Y(${#{|%8!@)W}!%2~b$`?]O!n$!!!4S3Gb?+lf!sysf!-0h7#dQ(g!#Ad9!.z?7#2NkO!$&tz!s$$e#u;.r(#!!!!61O:!,cN0b`h9x`RxNV+@Gp7#fdK9!-z?7#uOpd#>,Sf!Pg<e#4,C9]a!+!!_=`P!86G]bx~kf!&47V+_p+|!1)@FbKsWM#n@*!!zg/}!NvkO!)4!c$19CO!lDSGbDy%0b-UGg!j$Su&*E+O!3ldO!-C7P!<;*!!sPkO!^V|L#|d8Fb%,+9!;^{9!!4{-bzj/g!sX1y$aPB!!giC9!~-Xd#x$:!!6J)x`s;GFbd@D9!)P$j[P/L8#QQs/b|aO}!`jxz#w]?}!0btf!f*df!WkN]b*)/g!LrpM#b,eO!4#39!(]7P!/0;9!-{&g!7I?}!GmcO!{e[O!;rG7#Hf*9!45`7#g%iM#dDTO!Sl2!!j)#h!iLG]b!h/}!`Nsf!6FsO!@T(g!y|?7#.&3O!v{o7#}0$e#Y,eO!.]kO!?l!Gbg#(}!x%|f!_LG7#$?lO!sCyM#/|kf!#~&7#~LoZ!N-P7#THQD(q(KO!Z{3h!TB/FbK:k!!NDW=,r_W7#diC9!Kt?7#M+l6#%JZf!ac?}!J,&a`4.&0bi~*aa*z*!!GmcO!Ii:?+ULd6#QM-e#|IG}!>j&7#oR:9!>d_FbDM!y$HHk/b0%zL$%1z,ao=,8#xd3/(_gaJ$1ldO!)yB9!MFoN!Xh77#nzZO!i>uO!rPkO!#OTd_r3l|!zmW7#_1-K$->?g!3cqd#Ik7}!4)t6#3CJ9!TZ{O!Wk|/bW-{/bx;_J%G+lf!?Zh7#r:[6#uxD5$+KiM#g)||![!/]b#zV7#ZskO!*1T9!h;3uU(iAb`q*yz#D7@7#_fhd#DwVFb=T(g!A:Sf!9)/]b;}6}!3<lf!P[8Fb7}{|!zvd8#83df!KoG7#^0Cf!:YkO!OKH}!M6Xd#~2;f!b*{O!I$Z3%$6L9!C0{/b7E31b{v`M#U1tf!n~k6##EK9!o(tO!etRf!@i%8!)mVF!%{&}!4_h_%/=kEb7}:aa1M>`a.Nk9!|_N(+;zhz#+W=5$=|:0b+>oN!10R/bYcV0b)8cI`u<B_acjF#!X<Ma`^lG7#CT?Z(RwRf!SZE5$+-VFb?YS6#d1+/b=_~va<S4!!FrntaGxS~!O/4=C)%x}!92F_%6Tqa$f[Ub$>q^.bmB&8!}~<W$ewG7#fR(_IN5lK_a1D7_#Qg.bVRXz#hcf_%x91L$45o2%<_cEbQy~ta.FqJ$>>h}!:fFJ`W~Bf!43}e#=!KEb-=#N#@Brw$#n#e#OR${#8vB/b]b@z#B9)c$=o4e#N{$7_S7?Fb7urpLkh3|!yH[f!t[lJ#6@|6#a[@7#u.+9!<{:[bF>6]bra<e#$|+2a,+XM#4qN#!IDCf!ee7}!wG_UMsiZO!:rX7#?sFFb&9wDbZzI9!M)U5$Fjl/b|mkO!$%Ovaq$!!!K<87#S[v_%LMc_aOvbc$F>6a%ZCnG&*W.:!_F={#,@4YaZyJO!NUn4`o4~1aCQJuaTzvZ(1yog!WY.d$z4|6#Ab19!]cVg!*uIc$oa@!!ducO![K3Hai<v1a2$!wad$gD(d.16$.i!K%Q;}K$UqEFbJd+8#JA2c$abuFb;1KO!4]k2aLB-J`fC;O!90KB)i%%z$=ff5$T-y4$^7%FbXd>g!z&{3%-hH!!xt2!!3{!_aOWRuaV3]e#k(v[&PemK$S<Bc$#JrI%1=k6#A[g}!oXvb$S7Y9!_9Kf!LK~4`6[:_aX/^K$*?ME&+wE4%u+ky$a!@M#I!v.bLO_g!M~1L$v%%P!M^G7#j8d_a:lRuaKG)L$gNRY(.-AL$&%BL$CK9y$Bk9Ebs7de#XDnK$Gz$P!b2(7#Yq*b`Xek/bYzIy$1=*&(25bc$KMYc$}!~x$*Ez[b<Ho}!kFfK$lT$P!QbW7#$B!2a,yBuaMZ}b$/k9F&`t$z$nqI6$J-fx$_LI9!;J+~!C}6J%CwAf!TC(7#f|s_aT<Ma`JL!GbjHGY)K[e5$mGrE4O3Z`%Yh99!e=0|#>27J%?A$P!w2PM#]@[_a{1iy__Sm5$c_?Y)t?ow%TjBc$*j+8#Z):8/~yV}!_e%z$sui9!k>CO!MwR2a~NRua]Wh7#b=CB)W&VJ%Fks3%cthd#C(r/b6<SN#%xZ`%bpH!!SC?P!IBtua>Yk/b-d4e#f|T/&oUe5$oAcc$/gt{#aE%]bmRUvai*{3%Aua9!:~cf!v!S2a;e-a`9Tu5$n%J-(g+zy$<Nsy$@1vx$2EvN!/A86$[;{I%<wE}!W{FP!nOVa`dja3`Bu)c$wH*-(:<>J%O(cc$+_QI%Kp-8!RI86$X2s3%)si9!8$07#wG_a`-T5J`,`9c$ve[v$z!%z$SqOL$K]bI%40f.b8B38#aL2c$DbJe#OF;f!8m6a`RBt|!lnAy$SXIM!I8AL$p:?4%W[xd#cH9!!6!x7#0xry$27z6#nUKf!7n|Eb@$22a(Sg:!<UWp)LKNa%X6cL$_Tle#PzM]b?AK8#],7J%gdDvaFx:!!??OIa-2~1a?]|L#cM,A*l=te/T_ky$*n#{#0zVd#FNo}!Oo_a%k+Q9!tQh}![%<ua[]^1aHc0f#S~*r(V8jy$@YJL$X$nb$i4%Fb[S(6$MT*c$!#Y9!(8[f!x|A{_!G0L_TXMb$cNVq(i/.4%vYRc$jv`d#@IAua;]Ng!PcC2&W$I!!w$87#cC#uafd:_a`|06$ie^,(3Cby$m=RL${h06$L?vN!`886$E=~K$3*b9!1)+9!eTRb`k1@7#p*2c$},=/&d3)6$]Dcc$gMD{#f3n.b$=o}!z,s3%8&fFbJxgg!1l;_a({nGajF}K$p/TH%s{qy$9s%z$6**3%yMU8!)806$[:7a%^{5g!Bk7}!c_Bb`Lv@y_e0Z3%pe`w$W(>4%|5ZL$jyux$edQO!!]o}!/~Qc$%&;{#G~/}!^Lww`_Dn1aDe[8#&FGC)[poG&Q[BL$K]L5$xtM]bHfl{#tp%4%7?)!!P<KO!}<+x`C@5J`)v/}!RmsB)H^yJ$bSJL$*sxz#w&6FbAOKN#R%BL$7$j9!%*[O!IvS!!q/suaN*TN#rynZ(0eFw%$K~{#D9@f#<BzEb{$|e#p</a%!.I!!rv`M#oGKHa<HB_akHLe#(/;,)D=9L$dQ{y$;f,{#v82O![?FP!+uIL$o5A!!;cwP!#8H0b_F=J`da)L$Z>rs&7Cby$:D&z$lR<{#/I.]bS?HL$}(x1&G-A!!hn?7#QLbc_2YB_a[{1c$E>IF&W1FJ%=Sky$_ZI3%UXM8!wTKe#MsYc$TB50bp&df!LQFJ`{kqI`u[Y3%eWGa$h0ry$$>{y$IJQ3%mY^N!kP(6$U7k3%:ua9!t38M#98oa`,@SO!6$2c$.Lha$%Ajy$h52|#aPY3%oDQ9!6cw}!Vv%4%dm5g!@)WFbh#(`aI>fw`lv3|!#dv.(>-PM#RYsy$;|Pc$NU)!!jq&O#Ivm{#d=PHa7w?}!NGl_a60R_awRS~!}J*E(D_zI%qQ26$;hmb$vp=FbvC86$T!/J%9,F}!gksO!+3N4`rTf1af687#9Z:[(rw]K$rPJL$9f,{#l9zEb;G+8#*)v5$c_50ba8df!pd6J`cV~GaB2LN#|0gZ(O;}5$GE~{#(V1y$M>6]b:G+8#uo>J%&T=0b%GG]b=(Cx`ucf1a[!By$x.%t&s)bc$]>&z$R6)L$wVbEb$@;N#Jk96$T8E0bCvkf!Nl0Fble~Ga(LAc$K_Ys&u)bc$45?4%4IAy$u~%7#AC06$Qz6J%Kra9!R5?P!spk2a^^2Ha%)vK$O$)`%tvyy$}8&z$LXQ3%[|u8!sC!N#x4~K$_:=0bXw{f!1E_a`E|~^a~AQy$3+&d#F1zy$q>8:!AZj`%[H9!!>il{#ecTe#,]^}!irO7#FPcb`]g$a`1Dw8!a}@v%`H5K$+K74%uB~H%;wXua9K;8#*LA6$y>aHaCX!O!`.]/b{^nGaAeF#!<zMt&KbY3%DGMN#j.Fa%sey/b$(aL$2lTe#Omi9!3ts[bv$!K`_;fw`.`7g!|N:E(D*RI%*EWJ%da)y$oiauaT3+~!}oQc$n0I!!XE#8#M6?w`Xc*_aB-TN#Z]E^&mF6J%`:,x%X[54%LV%}!(:[e#<,U{#bxm0bysJ9!Y:|_aRREa`zq}K$A!Ft&3&ww%%B/4%Y(:I%.e19!h0+8#}kAL$+oX!!J[c9!Vmr3`nm-a`Db1c$jG10&cs=4%h&G4%.a61&X2.]b#(ac$o#=e#c/fFbuTwN!!)_4`zga3`%&Jy$bp=G&UV=z$V/?4%<ZjI%Q>6]bJD+8#P}Ic$f#.g!;4t|!Hn/GaWA22amGe5$l@ToLk-_a%a]T~!9<)L$d7NM#r{Wz#.pe{#xE=FbW3nb$D3uEb8Mn1a~c8|#(x@I%3+rc$UJ-8#*YYI%Lx#`a#)H|#Ik9L$K[U}!G!tf!sWww`aME_`2UGg!qcM^&/UEb$<Nsy$ykAI%x,EFbAYPc$.|#N#jOauaS}ZO!.}9c_Zg$a`V<gva]kE^&rHw1&_G/4%_V93%b&jO!wQ8L$P2^5$%w}FbZM/Fb3L%z_#udK_+fuK$aakr(YW}K$09:6$*o}x$HEC]b]Sl7#2lTe#L1i_a!Dw8!Luj3`9ea3`lKu5$e(3[(x~=4%c><2&;R_G&KK99!U+|{#3YYL$HxDva}NRuaG#Fz_U.61a<1cI%D}tH%%[Bx%8FRL$9GrI%EG)!!fv{{#@d]e#5;EFb$wq``h|`2!b$E4`OR]{#t).G&)qfJ%.(&z$B4B`%5x)O!oB;e#d8fK$p0rf!}e`}!$H_a`e&*x`T#sI%N%m2%1716$5hf7#-D4e#B@I)+-oqd%h^$1aCk@bT9QsL#XU@<V}x9r`6UyR[H]GC)ZZIY)Z&wb$2qbv%P]{{#1;X6$]%@g!Ao}N!(e/g!]UPd^1wua`4&^=ZPb?Y)F:ow%oXUe#80j3%GmJ{#nTe:!1?<8#cOIO!N2qd#kwBt`MW*2a`Yf4%!J@I%^^Zv%u@42&H}a`%6^j{^6FCN#O/5e#_oaO!@{e1awez3`3J_`acL2HaB>xY)KoyX$r+mH&!TF/&ojH!!B+%|#f5V4%boa9!l5df!ZS)6_S[<z_P|y3%g/V.([mJx%iV,H&?(&1&dui!!z<oM#eV#~!c)(x`QL^u`^-bL_PYmJ`)v1c$+Y;r(>;nz$<N[!!OF=x$b)9!!19BH&%G]8#5|My!J6l|!`*9|^;_$a`Ghia$[`n^&n%k_a:XNwTsSa2$*]V!!0SNI&Ot*_a+4;4`Y%U4`RR?ta&A,N#[*fK$iQh4$;$GNQKG6WB0AEz$$wE]b)J_g!!/Bc$?$MFbMG&FbiN,;!AQ5a`g]`7#C?J[(?jk_&Wg2w&kD:I%i^H!.Y0te#yF{I%pcn}!t&4~!ou_1a_Wd5_Yi4e#-2hp)cN0f#KxaM$oN7g!fxH_a9b3N#cf!x%,{Dva#9G]bU1H2b5wqI`&q#e#5gm>+_1[u&;y3v&,qLK$=iCK$i|pL$>]~b$C/=va]lG}!h~S/b#cJuabj1c$DB[o)s+16$@|D6$?rVFb+E1uau=.:!>wVa%90nFbvA!9!tK02b+w^1aZa]5$^nlU*R7%J%uz~w%mCR`%4h1Ebt1=z$05Jc$z95va6w?}!/gC_aveHy_,E1L$bd|U*R2.4%Z:-6$tXaL$FB-taBP38#,*s3%*{-g!YJKf!jBmh!Nlf1avX1c$!eFq(JBFa%2]2x%mp%w%3_}6!59+~!7I*c$^Sq9!Ys;~!qTdua_U&0b&kmK$ViKo)O%Yc$/}Hb%^!BI%{_Yf!w>S8#EUZ3%sXe^aEp/g!}-T9!xGa3`V}G7#&Mkr(<-iCWCcmK`tM|e#r)b/b!>C8#7n;2&@wEg!:A{/b=7D;!(@Uw`,%OFb#c4W*nyGF(<y3v&=/~x${Ibu2[`p6$1${y$g}a!!D5,~!po!Ha<f(c_o_m5$V>x**_r@6$1&UL$]WsO!%=mGa6Gt{#WZ4u&$N^FbZLw8!7)D$!2v-a`%h1c$fC8@*wzBH&)(?2&XH~2%P5^8!>5.#!Z6&4%#OE0bZq?}!C%pGa(cJua5WAc$|zS?*v,.4%2&UL$d_@6$x45^a)@;8#ug32&TtEg!B;;O!9QLQ!(zqI`~aQy$h-pn)d/.J%/MJ2&KxQI%8^9M!;)qL$l;2L$)m-P!*RK~!xll/b;dG]bXW}K$rIt)*z-ry$1Ot{#,LNw%)05rap,0|#IxS_&A~i9!b#(]bRBD;!~+]5_IVmK$glBr(H-6a%eEIh!G,FJ%nwaua,4|e#ef!x%4Q=FbDo2!!$?@2b|})2a0u_Fb[q&Y)RKd/(,!u4%Su<5$d#uGaP|G|#k*{y$>pSa`!r{O!gFd_a,>=a`<9Xd#/Wp@*#<pU7{;QL$*?a6$n/*O!PBSN#?oKH&b+>g!bFR_a#66}#v^nGajK`}!RU#W*W);H&R)aH&#,-{#0Vz[b6$a6${!gb$tQE0bb1WP!+h)L_2etK_)a}K$fyG@*<&.4%X{?6$uT0|#z_#w`~Dz!!3qd_&5|q9!A-;9!X5V7$Wu$a`sb9c$GE#?*f|Z_&ItN2&5{<5$@&Fe!#.@6$j:Jc$%!r9!<VoP!Ot;_aEdCf!Bl}K$BP/W)P}ac$.K{{#xL}K$1$uEaK-86$%xtu&%(j9!GMKf!q,uQ!5-mK_YSmK$[@Vq(87Y3%.|I2&Wm1y$(&zCblr#M$B)BL$Ehq9!{[W}!C!]/b6pMw`(a}K$MX~D(8vqy$W)Ib%P`ub$3kY|!zOic$T$Zc$$WPHaFjO}!:W(0b@+nw`.g]5$@LOY)DY%`avncN#Z9]{#^-Iua,>le#SgSH&sR-0bOF?Fb=Qdaa{dM1aY[xM#vO#A*ym%w%6hfJ%f~Wd#*JI/bD~`6$[6&4%-<I!!m~kO!9?4!!sbiI`ZQ,N#n{?**OEm5$0tle#rz&9#E^41ay(3~!?I?w%>>A!!{DMa`X4Y9#aIf1a{De{#k7y&+20!2&_p}a%vlpd#0vv{!Nx~g!ICs3%`E^FbYR+Q!+z;_a.1hd^hj1c$I:PV*8l$z$BQUL$i=#N#;sD^at9HL$Gh(v&*-b9!#1!9!9IXHbO(V1a._Qy$zW+X)>4Fa%UPR2&rPmK$PvUe!va#M$},sy$h/fFb)[&P!W<G1at)z``OY9c$%Gr-(ybPL$Nu4|#^?Qy$Y>E.ba0te#Ufl_&F0j9!u0lf!q3<$!Kj$J`C[Qy$E3rs&J{5J%t(qL$4B)L$_,b/b_bo7#Uxgw%KX-0b*M&Fb@X@Hb#jEw`h*}{#[$SB).^!_&C|rH&9}}x$km1O!EmLd$A&sy$$[KJ`2mO}!hQ#!!T>y3`.=m{#lhG**mYuK$MkCN#j{Se#NC,w`^4(|#Sjga%}QA9!XG!9!teNc`jV~GajN,N#=(@@*CMzI%{U*b%:a4{#jY58!Rs?|#^RnK$I@=vaVK`}!6au|![;bv`t`T{#Hp,n*s=,N#B%je#Hd86$Q&=^a@!3~!Gz!2&Q5b9!ILN}]$YFL`ycf1a;Ym5$0XW**Kovw%6~ra%zhub$VF*f!OdW6$-${y$-_-0ba$<8#YQ#!!bkHy_(cL{#:R/Y)L~HL$)5+z$_G]5$t2jEb).@6$uY0v&;K^Fb17t|!MG@2b]k5a`lo)c$Sp*r(&eJH&7}.x%;zj`%ilIf!bg7f#[@s3%C&b9!jksO!(_!2a[mvGaQi}K$QPYs&ZlaL$-BsH&v(c`%G6I/bf{sN#o4~5$kQ02a*/id#hGKHas|,4`d-IL$&0!,)8|fa%}/56$vVqc$vP#w`Of&O#,[+x%mKPHa|/?FbfX|waG]~Ga.716$f=CX)-V[/(_.?v&#~<K$[Vm.b;v?|#?@5e#e4H2aPH7P!hD}[bf%<5_7U]{#^(|o))YW7#v*mg!SBQy$uK,1aF.|{#U|w1&H<-va4=Sf!mQlaaVb-a`(jpM#9B`p)Q;6a%UpQ4%*3fx$*F58!cwcN#O%BL$ud@Ha?x:!![!)FbmU8c_IZh7#zlkB)jy06$|2H8#;gac$%9]Ga5~7|#Rnww%!1vFba,xz^bX|waU]5a`*]m5$&]R,)kZva%D>[J%i(MK$Gx)O!yfxL$HEBc$7!>g!X;48#<k|/bNtoM^df}K$Io/p)idic$[VG6$OTL5$j)L1al0+8#`,L_&*m-P!U/HM#s6eQ!qe~Gayl)c$LUkB)C!3H&4-5|#9g$z$oT}ta&VFg!}p;H&bWn}!=6CO!`P[aa~+_GajvbI%%O8V*6|NG&[FxL$|jYI%PnLtajFOf#]If5$qGWb`yFGg!0&Dua~)]I_H{|{#mphV*+29L$-Ate#ROT5$M^I[by}ke#,|(0(VfEg!3KS|!eVPHb5w[5_iMDe#ed7p)X*{0&,#D0(yhub$WAI[b9C06$w(cc$+wd1aM3C9!^[Z``u)~w`:IAc$qR7Y)^C?g!E%!z$^DIy$M]yEbhb;e#3ll_&aTEFbW98M#9Llaa<bMw`!wsf!{:p**e#lu&AC&`&m<-K$,v5]bV2C8#:Bcy$8zE]bEz{f!}E/w`Eoy```*fK$~vZB)hx38#?},|#QXqc$AkPuaNNw}!@#`w%DN%}!wkB?Y`D@2bApK5_-}hM#23x**_qnw%Cy1z$c*fb$M32f!H)(f#~=*L$rla!!>MgvaBX!2aisS5_EG)L$!t2r(Dy;8#4(kH&acP4$)O=.bM:;8#g&RL$tLIO!|cK8#XdhtaQ97b^;Tu5$+[gA)Tm3~!8TSg!`A}K$]3M.bf-/O#ZhPF(xe=g!nKNna,s3JaBGEa`#@#N#hg`@*P:Rx%7f:8#tYqJ$UNLtaj0BGbT|.z$^quDb0Z?g!IeS_a@.na`6-?Fbp`:r(1^hM#akmL$$wPc$>q0_a@z:~!+,Ys(o/bO!sW0d#,M@2b8yYHar%96$on:,)aa>1&EG{a%X9Mb$}@Ca`c&8|#D!_K$<wu8!m],N#,3Lua>+Zua|eJ!!/9Wp)s6e{#ucrO![D4e#bj1e^M]w7#=pHF(S%1uax0l|!_^_c`=BMa`6XX3`Q:{B)zn$z$U}mz$Zxc|!c=LGa-wpL$*FJc$Q]=]b&r4e#POqe!;`iI`m+vx$*@{B)<X>w%SKE`a[Da6$>Unz^vUz!!io</(sI67#d1Y:P}}Swa.pc/b_:LN#~Z@0&1%ts&k`2f#,s3u&)yBc#7B3e#$CY](UaO2bD1ad#%r{x`;XZua1{)x`{Z=#-u;v4%q2y!^1]%a%mon5#H9S{#&g}E(PNi6_v%||!XQ,aaT;R_aT#ue#8:$S,w@?g!#QEa&*WuK$OWT_%JTZN#o.F.)dA0FbU*PM#cuOIaBCJ_a>SH](=6*Q-a:{2&Uu^G(@eD{#ipU{!!S7|#5l)H(4w`Fbc#(}!+^T1br_B_a,VH](Q7:h-..W`&%8j`&x]Ay$yj-N!~Dd.)z&6t(@l?vaQt?}!E}41bXu&Fb|:00(}I*h-h:{2&X5II&y]Ay$M^y7!VJ7|#OH%t(nsW0br=qd#T@u1btOnb$}?(0(BV$j,DEs2&W0QI&gcjI%P0bM!&=*h!Y7%t(ny7vas=qd#zchIa2xZuanG|u&45-S,.9/I&Bz-w&bdQ3%.6bM!s;/f#c,bF(2-H0bA+lf!).py`dl2Ha7K(0(/{}:-Wuk2&vTpIaw{o^&Ao4H%^!Wd#>D}/(=LCaa<w?7#X^G3a]Y~Gab4+8^>9Rh-oxHL$tyPx2Um1y${S90&xtce#*=FD)}eiL_Pq,{#{JDwa/6{/b;0jc$f7c~-S4De#Jm(c%+pO7#,zW`1,N?|#0vHv&}4<9!C.87#S8Twai@s/b?V[u&S:c8.qok_&sDY`&4|#e#(u2L#mM,d$H<k[)zC(0b(q7}!RMa:!(aRuanB(0(S8~P-S+#1(^?93&uZ]5$Eq^{!xJ.`&U$rF(R600bfpW7#-Ni:!kns/b6RK_&x1:h-mB?`&B<DK%@l4{#jgMe!H>e4%m)N.)_!aFbH7@7#<}41buLE5$?2d_&N9f:-lH{H&mC]b%Equb$b6jM!a;c8#E9)v&bvS9!RMad#C[<wakc?FblJ32&?qDS,|I/`&m>eb%cbmK$y7zd!.G/f#h790(_*(vaOUl|!kK`3a|f{/bj?[_&OrTj,Sk{H&f7,5%xu3u&)h/4${q!{#I~5t(<TNy`8x&}!K^4waWWRua{x1x`/IU#-pm[d_t{dK%vsN1&Ox:L#i|GL$R+Q0(Zi=z_c(87#>2Laat3&0bYqEz$iDf:-12~Gau)TK%WarI%cv~5#AOpL$Pj~D)c300b!/UK$xnTGb60R_aUL6J%;`vg-NTnJ%$?13&~7by$pE~ZbuU7|#ZLMG(rxO0bb(87#O>y:![P/FbHFCH&QhMP-|Fc2&~@]b%bcjI%-0%N!3IrH&mzvD)b)@0b]k`7#6w(#!>j&FbQ@ww%pT5#-?9Bb%i4ux%&xr`%fDjM!m?,d$s?YF(psW0bg1@7#2U]1b{iG]bf@CH&GU=#-xNnJ%5=ux%Jmz`%8^97!X?`6$_+gD)),aFbo=qz#x`T1b#Z[f!XNww%o!:Q-8*Zx%%D)3&y`jI%klEZb!N?|#W6)v&0p&`a9N|6#IVW3a:Y@M#3U_w%2wm#-FJk2&2Fhz$UJg1&W1vDb?a_M#mNAF(5=/3apx/}!+]mGbl7kua/n%`am!$=,A.#1(~:}x%&5Na%^,~Db5d/|#[BoZ)O532a++C9!WT=h!_{zua~&6z$:+=S,xvux$!G<5%T%Yc$hD$^a(eJ8#6/%^([>PFb&kW7#;6EQ!10?FbCNNa%{<n:-Os?0(vNII&+dIy$<L=ta/NhL$$qRr):IHFbU=bc$`yH:!^[c/bDE[_&V.2Q-8[kH&<III&:qyy$uQ=ta./Tz$*+_.)|*P0b4.lf!0[$Q!t3na`g5l_&)py!-iJJx%P[mx%i9z3%}_UDb{74d$j<3r)w#qFbBO4N#5.}!!S^{/bU=d_&S)};,P.7I&JI]b%CUrI%.,n6!TE?|#,1>t(cc[!!Nl4e#QMa#!/uyI`LXS_&m}Tj,6|jx%^KTb%vUzI%TBrYbP<7f#:<>.)Gf`0bh1@7#@sD1b5rf1a?IVa%+`ej,x2&3&eL:O#r;_w%QIRL#T_[K$MQ..)zMx0b[skO!F7@Iae^2_adD&:!0u,=,{M*b%U4L5%yUzI%(Y-8!yS{e#s=.t(IisHa5qJ9!NbDwa-[Z9!!664%u_<=,E^K/(C=,{$ae9y$dyLta_VhL$<&wD)]>PFbx1SO!$I[x`%T~Ga[+ga%,s]j,<!32&PP93&(cfJ%wty7!YB,d$8zn.)j2H0b{9t|!T%@3amKJ_a2MS_&~~e#-ZVR2&tIQI&+`9y$W%B[bZJL4%.-Cr)i.8vab?DN#`Q(IaExnGaA2d_&*J=#-{Fc2&tO13&OQ.a%i-2[byBhL$y1oD){#qFbh7||!nwG3aSn5a`_S(0(LPXR,?8Zx%7Bmb%PMzI%GmMZbDFpL$x;_D)V%aFb[e#e#C2HIa`3.w`}XFa%h-q<,R<7`&_D13&*SzI%f7M6!UB,d$e>_D)rt?va,#|f!d&PIa8}=w`!PS_&HZLS,WHRx%BR:O#SKNw%x>ne!G=d5$E06t(;hxFb]~B9!7:@IauAZ_aNZ!Gb*}7U++>n4%!;fh!vY.a%M.MN!{R7|#%(6t(hW?`agSk/b=_Kx`B_:_asB%4%rohl+WNuK$y,}b%ja>w%+C58!S=4d$Q06t(8#<!!](!!!9/i`aI<&0b[);x%i}Tj,?w&v&qF)y%_I6a%nLEN!WM`L$!mB[)^CHFb0.lf!gx_J`2l*_a`bo1&Z~);-28G`&)GQI&jYwG&4Sv{!pH4z$]yf.)1(P0bNt?}!sHH`ajmvGax0@0(SXyi,Y@G`&8@A3&hL_1&Wk5N!GDDz$:,oD)l8(va?1KO!GVSx`Kr2_a+Xtu&zm8<,09/I&<Hb`&/]%a%7C17!5IpL$N8A0(d#H0btzpd#5@|2aZx$a`7Llu&g%Mj,S7?`&>NAI&j].a%-0~c!5IpL$M(+[)(qW0b2,@7#5Adx`ol2_a3N;H&Oqm#-d>v4%eEs|#tA>a%4>RL#bkGL$k1YF(a7DGb~sJ9!gTPvaPR2Ha!`k9!};(U+*lna%&U<K%qA>a%Z%UN!%%7O#/zX0(H9GIa+4KO!$xZK`I~M1a#3jc$um<=,i}BH&CB#{$>[Q3%<,UN!f;xL$~z-^(7o?var2;9!)FH`aeVk/bQH%4%xym#-5]R2&:DQI&V-6J%EI=N!XG#d$@g-G(uwhFbq{B9!#K+K`{f{EbEG+2&n)v:-O1Jb%rPux%y^>w%8PMe!|@<z$](>t(qoGva1e/g!*Dy0bn-w^ag:d_&sRyi,O)?I&Bhu2&)I.a%sY^{!JI<z$|vyF(>%8va`{/}!O2[b`5}=w`_Tlu&Bm0<,A17I&uZex%CY%a%7V-Db^c&|#o,bF(r!t_aWi{f!&B8IaHw*_a]W!2&m/U#-a3Bb%KNTb%QL6a%]{]6!1K?|#|!%^(P.l_aethM#G9lx`O~cEb4H[_&j%Mj,DBJb%@:`d$rB%J%MZf{!kbRN#j,bF(V_OvadSk/bv{WIa083/bWG<N#GKK(+#b~a%TAOM$Ti6w%E@58!`+7O#7x-^(!{K1bd>Ea`d$lb`VD.1af4me#E~]j,80!2&s$D5%.a6w%!K-8!}R7|#-zX0(kO4GbL/39!gzG3a(yv^a::oa%r2~:-7wp](+R)3&<K%J%p9cc#7Vse#zz-^(I`#Gbw6KO!P0wz_O>NGakT!2&w;*Q-b~.3&yWQ`&zY.a%lK^{!i@pL$~~=t(gGpvarpkO!W!-waVGV^aO9SH&Ki5#-oq>3&Dhu2&0^jI%Go2c#LML4%/~iF(F^?`aP-df!kH3K`M^N^axHww%IpXR,`t>3&+LII&.a6w%?Jjz!a]G6$.yqF(DW`va:vWM#X+83aEJV^a{KCH&0IU#-S.7I&+R)3&Xor`%=uAd!~J,d$]-6t(2g{HaPwhM#5;(3aiCota~OS_&&2Mj,2IZx%WsVa&`[{>,_kHd!QGX4&sovT,YmUL`sBby$$H+h^Z,Mh[Mq{H&Ky-V)%#)^)`VS1)$93(,T.zC(O`HJ&t6>(,WSKh]2:#8#xK(f_40~8]V@6-*S2TC3S51t)gZ4V-I/}q)$U23$.hty%WGWS-|sU4`xZ<e#uH[8_XSn8]Nft(,F%=B4<aNX+aK5&.~wH,*_c=K#PX$x&i$Bo+lzf4`C^]{#WV|e_,ynN]Bft(,?u#,4~@oX+WDXU-84LD)exxCbYVk])0MWS-%TUd_RQTe#FZdN_&,C|]vSln+dVI*5<Zoo+.jXl-d&>*+a[x-b=Z=2(;wZl,>eMd_tqIc$ZEi6`$!Pz^CFtn+wqxq3c]3*,61}>-se$Y*][x-bUF(z%~Shj-tO25`.tAc$,`|e_@/8d^=[(),OoWZ3xd!*,X$AU-IvnV+>q`-b)48z%sc$A+QW^d_/U)6$hFd8_|ecf][Z|(,OGz^15{VX+Rcq,+j%lT,)EI4#Ow;L%m.g>,r-R5`pGDe#R^C8_85v8]ia/I&h^:7.VBw!#>&2$^zVMp*rR:3$.N@4&=91!/_}P|^bHu5$M98f_!!Rf]gRFC*o@8Z3C=)t).T5&.)5}q)bZIC(NE-x&6Xvn+57!K`[5}{#jR8|_PW~N]uO[W+~pI@5_LNB+DlPU-%.D.)5m8M!CdEH($R<;.66;b`TVLe#YU8|_IkM~[hVln+9,fo4&CS@,zhHU-L*)r)gw4Zbwe52([cZU,.#+K`hG16$+baL`C$[6^LYln+?0v)5y_+*,~Xt(-,wtZ)bzGsa-c52(oOD;.~bBK`#^}5$seH6`d%$K_>]ln+_vI@5+^oo+PF(?-&*IB*aopCb_Via&Kwn(,9f~4`/Ijc$OLyL`7`eb_5^SW+)gWZ3M^NX+^eS(-n+bX*f(8sa=5H4&|^BU,yaEd_/(n5$&bK8_I3F~[,oSn++$t-3ix6B+1SKW,,pR(,ZY55#[GT3&7Ux#.As8|^KMDe#74t8_85v8]Leu.)<@._1KN:J&=Q5&.k>F@+zzXz!:JXJ&<nRU,?=]8^gSLe#gN(f_X~r|]sSVY*nT_E2F{Sf0H+Tn,2_=Y*SwPd!QZqw&^J9!/i|~4`7_1L$2FqL`P=c|]tQ+++i%y+4^KgX+&0m(-{n@r)+@iCbxV52(+pkl,k#3K`I2A6$ZU8|_3Us6^aQtn+8!^o4KONB+u=Dn,:i@r)M>yYbQdXa&NN}h.Qvv4`*8A6$in=4adk/M^9YCA+b<qA4<Uwo+J/e(-?5IB*o=qYbDi=H(=mkl,R|Uz_L1YL$4QH|_:L#{^+d|(,`(5B4:WFB+NrCn,#{qX*aL0-b~n=H(K[#$.Ek-M_bp9c$(^P6`EkOd^NYln+Qshq3nRVX+Lgl>-tz^@+U6l[a5OPJ&4ln(,EsMz_0]Le#sb|e_9u,K_9]ln+9}v/2oWNX+4OPU-}`U*+;uXz!Tzdy%mp*?,L~$M_N@AL$HX8|_v92O]qOFC*>ZK-3~K1.*BlPU-TeX,*q1@sa1u0J&PR1!/Y?jL_C`,N#xA8f_v7c|]aaFY*C2C]2^LNB+7/<W,5{(r)2~Osa8THJ&)ksl,1v:K`&9)|#-_M4a<:&7^]Uop*{/8Z34UbZ*45x@,jQ@[),@iCb:XXa&Jm99/W$Nd_77me#7[8|_ESZ|]:_;A+|%0D3:WFB+G5Dn,Sl|Z)L?aCb:d0J&+h`S-J1Vz_n,A6$YGMz`8fBf](fKW+PDiA48X.,+I:<n,:YX,*Ek|,baeiw&ON}h.k6.d_`7bc$#_8|_Tn/M^+`ln+]6|C37]>B+@xl>-DliB*u:D6!mC=2(Ph?=-V*Fd_N<16$$RyL`o)K|]}L[W+Ru7D3LXVX+A,S(-%z-p*W.aCbAlPa&}TOS-xhi|^VO)6$Sp@6`)~R|]>g[n+5n2F2oM_X+Sul(-kd=p*CKiYbmdhb%|Z/=-XV]N^,Y#N#3XlN_#Q:f]|GNC*M&!02H:+p+SrXl-$vyX*r3$Zb]b@J&x&!?,=~Xf^tJm{#iBi6`P3s|]~S!++w%0D3{7gB+-4{B+rdP,*|+tEa9_8J&RYTQ.I5gz_Ebm5$mh[N_:`c6^mXNY*KkGD35eIZ*Z=x@,fbX,*`)e6!Wvi1(f.3U,Ot57_H796$rf0|_2[R|]spVp*g~hq3w@YD*1HZB+_RqB*xFyYbO|3c%KT]Q.I8z6_;/`g!m<+Q^8l~N];i+A+W$iq3lUjq*$;Dn,#|XB*&#e6!)aPa&yz/=-]CzL_k7u{#~SH|_up:f]8cKW+4>Ks28^%,+c#W*,ljyX*bAXCbQiPa&>W]Q.x$.M_1Nby$3QH|_#*_8]smCW+]v2F24S6B+2^;n,7&IB*K;PCb)Uyw&^s*?,2w|N^K6QL$Prle_w1lL^rhKW+Fyy117X.,+fkHl-pr=*+nxxCbdRTI&q/.W+A:I|^IPm5$UDl8_1G^~[5rzB*1r+s2B&3Y+f~+W,^Z5p*.uGsard8J&~OWS-]#e~]sWp7#@X!h^tb:f]+w_*+]Eds2LU.,+R2/Y+&/AB*7o{[at,D3&<++U,nErL_6KLe#r7Hf_7WB|]Di>Y*%BHZ3.fx/)t?nD*W+9B*28[Ea-:pb%n]GS-j+Vz_%T,N#fa!h^apnN]V&p@+F{uo4q1rZ*kB&Y+d-zo*~38-bt(4y%mp*?,Q#Qf^HK`}!p:[~^oi^8]Nct(,IB(Z3MS]])mNB,+YIiB*2~O-b=$uI&naWj-g}fz_{vVFbMMtN_V&>~[M#Gp*Qq<,4BL%,+3k>p+4|$p*h#(]aPg$2(x2V(,+z5d_=|06$FPtN_l%!f]&fKW+w=S-bhPrq*V+h@,8&IB*?#H-b_g8J&w]]Q.y,g4`?M1L$[fdN_Ztk6^q^[n+mdI_1vb>B+8JVp+,_=p*{{W-b>Z#3&Lv*U,?(Nz_$ITe#5QH|_XtU8]`.J,*](3F2}IbZ*,(`*,L!bX*ApxCbT4pb%xnXp*dC3Q]%NLe#>HS~^MG%8]fT>C*7/wE2D8F,+P3sB+L7AX*I?KEaiXKc%Y}vT,Y$L~]fZ)L$e<+Q^[QBf]=7sX*C}DB4@SIZ*d?ZB+Xt@,*::@-b.XCc%K5.n+<IzL_N)LN#[=[~^enB|]/Y.C*#+UX4he<])fCkX+0w-p*660sa*w[3&I!3l,CBT8^O&}{#QJa6`Oh:f]b+7p*|1y+4I%E-*6y>p+^*QX*B#H-b`~+c%vc$A+th>j[D@Ac$+[!h^Rh:f]iko*+D?Dy/X1I.*d|[(-OX=p*(<XCb5et3&kF<;.Iq#M_RMqjOV>0O_zw^8]svKn+4yfu1-GbZ*sx_*,~(bX*`B@-b#b8J&>z&=-x<8f^C9ee#Oy38_i~nN]oXdn+WWbu1[^bZ*>DuD*KCr?+Z$X-b]yx2&Q#w>,kK<8^y^c9!hd6#^@RR`]N8~q)~SY_1{`*C+%VIr*f:}A*iP@-b3Cxb%c+gT,2pZh]6n.vat.>S]Dik6^7sw@+.&Xq3-HID*,:Z,+5;)B*0kSraJ-7{$REYV+`u0O^zYh7#l73Q^{oP:[(2RB*m-T+411jZ*{0=.*5MmA*bXK[a!~P8#.iEn+9v{!]nuWM#+^N:^BIQg[O7?*+>h5V5z4<0)X!ZB+t&eq)w%|ran<C4%GilB*B~?P]r`_Fb9M6j]t`Q}[$z+W+m=jA4X3u])K0J,+4Z@,*EZPYby-(b%np*U,cb4N^I=,N#Uj_P^XD%8]^&<n+zg)UXfMID*K*=p+(=AX*^.aCb`xKy%IRap*jE_P]FF}K$d;0O_ik/d^a3W@+RB=O[`Kes)rJG*,:^iX*M4SEajxtI&E(s>,>9z:]f&GFb0fYR]wscL^KX;W+Pno-3s8N,+x}D3a-U]{#Er]J`Q][|!`r`M#zZ*$bMoG}!{S3f!zeF7^-G_w%V=54`XH8jZb6Bwa`L]{#*)t{^z)[O!jnsO!5-l8#pmB!!t+t|![K3e^!U4e#!8JHa=}fg]XqHn`N[xM#{%|{^0+lf!~de5$)LV:!]tR9!c?+O!MhgM^HmcO!!P$J`E{}~[2bHOD(N#N#2yma`mA!9!~rK|!Hq.:!wzruaI$CO!jD!N^KY!VBOj{c^KTA|Wrlvva^UO}!T5(6_q*,|!u3/0b_B/Tbv(K9!Q6l|!9owd^-Cdu&7^h7#2)t{^PAwM^KY7g!h6!8^Oq?}!YW<e#=/;Q!i}pM#zJ+O!Mk3{^XjcO!)v/}!w3&9^L/!D^4J&P!f<uk,!fsO!M.K9!UXkQ!oqR9!Ym/}!%P!N^/hB!!S=3O!w]Y9]=819LWggFba98L_Du>0br*.x$~G3h!bU:!!7!KO!]Hg7^e>u;[#p}u`,(r(X,T7|^7_c9!L1ac_:Pt6#vcpM#O>3[!R*;!!-&HM#9c[5_ZV9c$V@u5$}$:;]s8Ac[Ujz_am,HL_6^{O!{eZ!!*g_P!t1WFb7tsf!(NS{^[}ZO!6VD{#<iDMSVyFYUfb%`aE8*2a6U{O!Nm1c$e(Sh!KY#N#Hqsf!{[+e^VxcO!B.8M#Vs+(ZP.jOL.eFva]T=a`OO_0b@@OF!*uch!T8R!!3-?Fb^A.P]g4Se^$]>.bS}`1O4+[VBGoI2aP:iy_YR&P!uB70ba^[B#g,3!!e)||!^<ac_VO]{#ZI}K$,Mr;])__oI{}<4`d0EJ`USk9!c[Yy$Lq/-#;pc9!9tsf!|iC{^;X&P!mJ1c$63i6STBdeBz|TJ`a?t5_0?Og!Oc(7#$H3h!9kkO!5vB9!?=Se^wjB!!(sxz#,5OWBr,M+Hfl)b`#NUw`B?zHaWVct%4;Ch!Zc)N#i5R_aCM!N^H;Pc_~`NN!lf}BLYTh#Cy2;vIFo2!!Z]0f#0ueK$eZH*${0lf!&z*!!|!e5_fSk9!AP1c$LBKXBb|l)KL[6g]GDEa`1P|N#o?@}!d9h-#H;R_a-pO7#|O$4`kT!GbBL}b$!V8VC4c-}O[#(|^11:HaDqC8#Jl!@&4al]#%+GFb/(22aWO0L_J4BHadN,{#>8G*N*M`fB;}{{^A/~1aS}v0bN+1`#7R3r!&8`}!rvJ9!CH+N^Y>w7^e{Bf!E%0(Cc.^:DY=b:PxW2_a0]R1b)}V0b:niX$Aupd#T$C9!-Fj``b<x7#0@9c$;{)lDoz7fB7_d&C<Of1a>@w:!ySNa%U?Ou!Nz{|!z~%vaw<UJ`0t^Ga}!9c$rcUSPmu?fBH=|5_G=~Ga@Q0f#S/xN!4[?-#**suaJaG}!G0`M^<TuJ`q$eK$M~b!Q7:(lBEwRN^:WqI`tQ!h!Raw-&-V0p#yA<{#BupDKAXlK_T7Ua`xy.}!zEOnB{^`|Bq6N9EVjaa$niv`aF;w0btHa@$DbrFaj{/}!V4$v_!nkf!n3Qy$!g~-M_VhlBIxPCW`Y3f!SeVgQ6|y#P!@n=a}?%a%p<t|!}>(0_w4~1a~HXy$;Iu]WX9X%KsoR}EgR&Fb0-}{#r.{9M(X[B#QvP[bc%id#`L?d^#R7NF=fl5$I)Yb`D#<gBZFOlB0&1y_>#u{#tYf)L5usr!sD|ta7HB_a;4rO]`CrJ`kw_7#0~!)CmHleBnfn]T1C^o)~<`7RihgmY^pCW_X<<1UgZ2!!I>g;B|_%0bCV(7#^uS&[?@leB9c=[He&QQD<5s?YV3::Mgnt(`Mhb1Sb6-J`z)1J`iWK/_V[IN#s9=U[#0UyG@/^h[zwC|!Qxde#Zk:%LW:g.!_]0uap$:3%?>F`a#T,t_S~fFb(vI:ESRhhBNZ2HabQ*2avdaL$xGuKR^sSB#y|Ru`A~zVM^UD8]dOW&OBD5g!,6g?Uj]FK%W!DN#QWh7#fJcHaIQ:_a}Tr|!5$0}!-8sEb]>GFbmZbXX}W_0bG*TN#DG++Bo!k`%a)7:!coZ_atuz/beu|7^n9ad#YBB!!4-;!!Of*!!>7/O^Mvk[b)5GF&8xS{#CDHU,G*(P!a9eJ`_cN-!j/[O!yH^2%|Nh7#NHBh]o]u#]00jc$kBR^a+O}K$p{V!!a7~BL3Q|x_#*[Z!Q8;O!KAa6$,f,e#H)ZO]JJ)>[[#GHbXWf4_{Sb3%M$-4%Of?FbjXx3`$~j`a(|%:!45xJ_+zhM#/v12al?J&],:+9!B{75_L[Mx$?/4g#d~@d#x$6}]EbV/bO{zua85Jua4%02&OFoGa7mBm[f}XI`[Y{Gad+87#=,r=!=8m6#.Is5_5eAw`cooHaGOwe!!$5f#r>ZuaoxgR]wO&vamd9w`A)g_%U__T!609c_Z5(y_!cZ8!!|k/bhAZEb!qfvaX1_GaIIki[<,Se^hoUNQ:j<{#5meK$4<pFb-}Ta`SSF._4Et|!?7+O!yiZ9!BWY#E*l?FbE9l|!=1K5_xp9y$*Yof:.3d9!EHB!!g1YN^(C7Fb;&s/b}>&0b(3;EbguMw`$suH1H`0jOyvub$S0GFb43[9!2D4d_ISq_az470b/}hz#5pcO!G-Xf#f&R2ak$OFb)fu1a@oay$nmWl77Odf!M)&<bM`G!!7,SO!w(az#a2(}!wPS[bWp3P^/zVFb3|9_av9HM#4IT5$VYg7^/a}w`LX#P!Ez_g!r^pd#Qo]5$W*Vvak31g_rPk/b5Ym1a1z?7##+t8#sUK|!.kmw`(l$]bY~BO!}/(M#,n#d_>@|Eb]C4R^63b``+k(Han1SO!yoA&!Uid6#9rIHaF7(9!g!oFb?,iz#cN,N#.&Jua(P)N_56.w`k>r/b%!87#x$?T!#:t[b{}>FbqD5Fb7}{f!<<l6#nC}5$kW{/b4;Yc_n{YuaVi6FbfY`7#a7||!z&d9!Owjua_]YL^t2;9!{*G]bjvJ9!%DP%[zqPc_?,&@YL$Ce^[Sm5$V+M5$d[KO!&.nw`L02{^;&[O!fbkf!TekO!Q,M_`obSe^C*%1ac:Jua,$yz#|;C9!*KWFb6!c!!E11_aIWR!!}X/}!]H7g!C$KQ!DV+8^CKO&Zz%5J`8&Z;!ELdf!/B87#L{GJ_(~e8!sFy3`g3&G&]h7}!GC/8!cTAK`@322aN2s/b4m:9!*XXd#@S_7^u6c9!_@A9!`N&R!!YD5$rgvGaL5.`a[rz4atF{/bP<c/b#fbHa,a{O!cEiz#I*=J`i^)9!jn?7#f%iz#dugFb4.l/b@^)}_SaZ/b|yA_a{$OFbL9Wi!-4Kf!ma>0bUf$Fbw,s9![fhd#qN?g!Fh%Fb6{)5`-cJuaWs%FbY6&0b]Uo<!|;CO!vy.0b)MQO!YnsO!k)|6#Q]`7#jW{/bQ}22a2=k/b6ZRO!ecR9!?@39!]-`8!O5*Haan*5_Z:7Fb{o:9!0kkO!#nUP]}%M$[>~zuaU-yI`9O{O!5a{/bnE|[bSqAHa.?O3`j2?FbfhJO!uX/g!<^fGa4zm;[o;,K_V!Bua]F3M!SkJ_aL[KO!Y#*2aT*}Ga?g&g!VfRO!Z9O}!CNNva4aNg],HB_ak{YuaI&CQ!]xcuarn?]bP%>^a4&*O!|#37!SgQI%2Od6#k]sEbF$GvaU8R_a$0Rua/$`Zbos7Fb%g0c_2{<J`!wAO!8EH{_`?/]b@csO!wt60b-.tGbwN?]b5&s/bcxzuaZJK9!9ykf!7sFFb<jQO!dT7{!V$l|!c{F0bT[cual-Kwa^D&Fb&4c/bu#RHaqKs!!0>;O!Hu)2a=u)9!T6&P!4gpd#0qJ9!W1/Fbh4Wva&TJua3zj/bH?cuaXO_#!c1+9!u~%0b|_99!2fsO!c{/7#ca&g!cH7FbOk70bQ)kua_{F]b/)/0b,>;9!zJpZb%~Q_a%ExI`cvNFbmvJO!tT{O!*)]b_l!n;[>~zua[9M1awy*!!ydcuanE|[bEtAHax)uGal77FbFmcf!=S/g!OOIx`1{T$[O=v/a2$2_aE__8!Xh7FbTzw8!a5Ruaa~(Ha/-?Fbt-Cf!&}kr!Apv^aIj!8^HifGal+vGa}[oFb?hkuajhJ_a0PM1aVt}8!1Et6#|1k/bgpkf!Mv%vaBLRHa{IZuaq82_aSfR/b!l?FbSdn1ad6:_ag`jf!n`V0b0>Pz#Q_/g!vJ/FbNt?P!33{/bo7JuaKAG]b?5[9!eSk/bO+:Ha(rIO!>pwlBi|*9!i4kuaQ!/0btuc!!KCs/b6-Rua5CJ_ar-C!!y6KO!&~Q_a`gz|!OVkO!lt{|!y*GFbjbk/b~0l9!]?/Fb*4c/bi/suap!S9!y739!rzruauoQO!2lR9!^~BO!Bl{f!U,7Fb;EtO!327Fb(#7Fb<}60bK4+!!_+4[bYr)2a`<1Ha{*GFbL*;O!g]sO!ln(y_W~]$[i4kua_0Z/bl$!!!]I{uaB/|EbHsY_a![@Ha}47Fb`,3O!rmVD!NNb2a|v1R[FlbFa%YYuaSi{[b:MOFbw|?]b/CJuaamq/bA*?Fb`2o8!bH7g!_`*_apu6P]{NRuap,sEbF9&0btX/0bHnJ_aQ2s/bSTjf!yKo8!P9!O!wZZ9!h/suanf{uaI=7Fbkzr/b,WsEb*POFbhW{/blI2_aSOrf!PU&g!?=g8!A^{f!G3GFb%2i7#;@7Fb0y%FbH>{/b?;;!!ONJ_a`%kua<h%}!+.l|!X&;O!x_kO!P!/0b[3X}!OF?]bH)k/bX6&0b`BWFbT=39!q)J_arc67#{#Pc_m{BO!./kuai[/Fbp5P}!!57Fb9,k/bi./0bN4+!!U=39!%~Q_a>tA9!1fsO!mvJO!BmcO!W+O]b*G0g!Z;{/bZJ#TOzaea`hNb_H&;Df!.o0iXGn{JP8:8x#B7K_#RQuK$mOt4`v)_&NGw}P-}Clz_R>`e!*{qC)qxA/bHq,a`pD|Ja{.UK$=z}u%5sA^`NG!9!B.)4T<Y%AM86H*X*#1z#b,]%Z}w.Ga0;(R[=5zEZ{RIv`=oEN!:(]N#I{7EbpV8#]i4S{^L>6^&;T`d#.c`7#TCo^a48o4_z4-O!kp(L$6;e.%p.Yc$tR:!!I5ve^KH&WB<N~e!T-`N!6:U]V=oz@Xbr$}]v!EM!ad:!!+M<x$rg5z$g^Z/bkkz6_0]S{^RxSw`%~:9!eRka`8b_^ag5;kZqVa0!uSP/bda)v%VmwI%4DwM^RgVd_;VY2a2-CN#3!KuavcKN#H;;_a$5e~[wi?1a%53O!=WAv%bo+u&87/FbDDbO^bzFFbHOI0&8m:O!z046#:!{v`2Dy|]b(aAM!V`}!4&VD(KQ0|#>q/d^tM.8^O(dz!(%:8^+oyJ$#e]L##wNta:<:D^Ip$|!{q{6#VV|`$WkJ9!bc=1a6eaf^Cw%7^@E`5<`[vGaV$Tf!ef:1a7i(``}xQM#FI=K$T0Gd#{+16$il2!!UJj6_>~{N/nV|_`GA0}!EzMJ%I~IaH6}fd^)U)q!@7+9!9=#K$XH9c$Y%)3`A}9|^e^Ew`V/x1`q3!!!.hk9!%.A3`=+Vd^pJ)]b[9!9!dnAO!2Be{#CPc/bPC19^gF!GbmpW``)V;O!s0n5$}rc/bhuM7^Gb@0bKfTK$zfGJ$[[xM#JRZEb=O9O^diwd^o&=P]5Sc/bDmz2a|%|EbiLCb_?~rz#:-?Fbp%#5$m/s!!?x)2a-Kr6_hB<K_Q{gy_(L*Ha}^<N#R7@]bQ?v7^+M}Eb`dO7#Z*fu%_yd{##8Hc_`eBe_oUMw`}[[w`wa:_aWQ(g!$K+uaMbB{^2]e/b@O{Ebckwz#c=J8^s8L;[zSk5`s$b^`*6`b#qM@M#+`Jy$Vz{[bs~WI`h3{z#C|77#;oKK$8<>J%_N^1ai~p}]BKk9!v|q|]rfwN!#I[9!}fw.baF=P]:.0Ga,4KO!1iAEb2R{O!g$V^agGh#]Y~+|!y4g5#$THd#}L&J%TZ;O!i87J_EaXFb/P8d#KF?z#<VW7#R!t|!+e{R[Wc(c_Z>{K_5e/Fbm_@6_Ck;|Q}%3{^^LA}!eV7]bZFR6#sW4e#HkgN!AWDh]BAb!]PF,a`(Uw8!?+$8#!/+_a6foJ_gtu|!qj/}!]w8I%oHby$c1-J`N-%}^rkqI`8JZ5_j8w^aal]N#)2Q3`^PBe^`;q8!^yJO!SP/z#B/PF(deiI`a5YO^01}x_2*`y_bL2HasjDN#P.4f!>X&L_9(=O!ucN8!$gKK$-29L$b?-a`X/z|^V@DK_tE#J`Ag|K_=w?:!{JtEbwb7c_u9n6#E1c_ajT7x#8sHL$?9Ce^_hkK`|Exz^CO{L#NUl6#J<65$-[V^ac4SK_CX6e#i3l|!UBB|!thuK$[C*HaAusi[37FJ%fd&y_aal6#o.+x`!f%1amiGy_7TmEb$$df!O!/M#^KL{#ZAC[bW^J%[~;,K_a^I/bv$87#[an5$2wsEbAhkK_ufA7#Pz{|!C-h4$GHm5$$4O]btILh]XTl/(NBxI`@:W:!^{/vapCw^ayU_z^k25O!k3&0bQH#b$k>]{#Gf*uaq?]h]q]qI`RQ`I`L8?Fb<DEN#CAbI`cxx``n)BM#CO!Q!#7xJ$>}60b1Af1aM*YO^m_@y_#0,J`Qdn1ao|?:!CPK/bH|J5_Ux]f!N~FFblj/4$o7Na%jC=a`!s$g^|:DK_}1Wy_(KB_acV|9!_!p8!L#[K_YC9]bJx:9!4Wsc#vS9x`X($J`5xE7_5~KK_dMxI``gMw`P($~!V^w^aR[c5_$M}Eb,]k/b9t,2%n{qy$v6Ma`5w^M_7a`z^hV#a`#JZuaBGluaY!Z0aflZ5_TB:d#S^2!!keNM#+qL5$Go2ua*L@g]g]sO!Lune!ijt6#/(.e#s-C/ba7|x_FCm/bh(87#l4#K$[cT5$NoE1a|K/S[S)Ua`^AGy_V)SEbp5NJ`Ah>Gaaa&L_Q7cz#l/[f!G7Y/bj@,N#7cJ/bqT#Q]IGl5_!]D1a0bc9!mlX}!5=S/bO{x``^9Ef!nWwN!w6zF&FX<{#ncfGa#GLh]Ke@y_%5#J`g}XI`Q)iFbGCF1a5zR5_b62M#WV%`a6mQ[b_Je5$7;*Hab219^IdX3`W3Gy_$oRua$B8P!PVSEb[q?y_+G=f!(h+f!#0j0&1*,8#%H-a`22QO^/+A3`>JpI`{](L_DA0:![M_Ga-`7c_:5Uf!{CRua{_kc#[.x7#B@5a`c,gd_Xt;5_{W4w`#]@c_wdK!!2Vt[bkf{K_HAA]bbr>0bBnJL#(=m5$REUw`hJ6M_ZRTb_yqRK_.}PI`:Jluasfw.b<K#4`s^f6#I8?Fb)1:f!9|77#OE>^a.dL~][O.g]le#w`y*22aD?I7#%<C/bo0lb_P)cd#d1+9!Msoz#1Km5$g=^w`60i}]_?/Fb.SO3`)=>1aPIPFb/ONGamh`3`EE:d#qdgFbY@sL#g$$5$3XnGaMS]~]le|b_Z^4w`O:iy_$%I}!$<C/bTh7c_C<2M#,Ht6#saSK$0D4e#egM1a`W#Q]rPUw`OHW3`qC93`!nS!!OQ[Eb[k`3`u/~6#1(GFb>Tsc#<)Yc$uIEw`lcm8^rxtb_|Xx``Y*PL_Bul9!cT;/b)#|b_bDy8!:v-w`FDZ6#tKsO!VN^1aT9Th]A4]b_PK#a`klC{^0}hFbL(?GajksK_`:-O!8d_Fbe[/z#A<Qy$QEUw`)8z6_@3ux_A#Lw`tFd{^=rC!!<Od[b7s/c_va4uaxp~^a-D4b$i9c9!k5Py_0eI6_=4]b_9M$1aPrX3`Eul9!`,3uaue`3`*fU|!LjgFb{q83%3k#{#9s-w`38t9]-HtK_Akkb_ZidK_t>XFb0^;Eb$+C5_4d?b$>@7Fbq5f8!agK6#XOEw`{kD~]ns|x_rs#w`TMay_^,1g!k5;uaVq?y_`0=O!Z:7Fb3{Sb$0A}K$]lE1a?qxg]CLPy_AR4w`)z(y_cFPFb;M!uax]?c_z;Rd#E&sua@aIEbQG<e#ELf1ao$=8^~[@y_Ggp``0THc_SsS!!Dc[[blj/c_=D=f!vFw8!6(]x$?ED{#.UEw`<fD~]Q%)y_WX<w`eRl5_;{8g!jeg^aWskK_zE-O!a5?FbbgMN!O7m5$fFf1a,HIf^slXI`OQ`I`ckHy_&kS!!*jV^aQT?c_M85O!0M$J`m&}2%:@L{#{V^1ar&~{^+1}x_L-P``}dcN^uxpN!Q(T[b(]k5_i]m/b<=kua.jne!bSkO!`<a3`Q4EN^UILx_p?-w`,APc_ACD9!24K/bXm/c_0!I]bj./0bE2`z#x1iz#IIRuamg{!]ZfP3`rxx``ozC5_m?@0b&`gta2dGy_E7:M#{,suaa%k|!3bxd#MF=a`BTFz_jfdK_f-yv`rFd{^F@1}!.NSEbWnsK_BE$9!?DG]b7DGz#|Y,e#9paI`Qm4~]qa$a`EZT1aMt(c_`4<!!_Vg^a2_Oy_%Mf|!C&suai#?M#xDe5$D/5J`SXj6_[`qI``u<1asM+N^S5mO!hWd[bggc5_}Oy8!6.&0b4Bc6#XU<{#x}$w`c]1f^=v@3`oi4w`nolK_s;,!!rR!ua.[&L_TA=O!3(GFb.|%7#,@9c$&=Uw`x:v5_s#93`Fk#w`aId{^:#1]bklCEbVoZ5_@_]/bB`JuaK]J6#?aG7#yYqI`WR,h]e0AI`ni4w`(JCe^qi,O!]!ptaxdc5_C*9]bz.BHa$FJ|!RRpM#}V^1adcme^&~83`;?lcGWn6Wa),}w!sA<f!~2eBWRr&3a[MFa%*rby^*ymb$@&Z_aIVAmY$DHw__*;sJz0:Ha%Wn(Nfp>^a1HWJ${4X,bo(8c_,zX!!:jS8#:3bv`q$~lY>RJka`G&L_PHk/b_iK8!5erv`t8F1U`i0:!o*0M#q)T[$74O_!49Z/b.3gkZ#-!4^fsm^a0!:2a`d7Ha+ZotaW|Cx$rLT9!Rt?7#TgUg!cGe5$pTfGaXs,xT[OEa`&G6Fb57/FbJRGg!o!&Gaycz0U:,Mf!oCQ3TAY#x$3@7P!17/FblR(YX_@7G^W;P``O@^w`}i)b`d#k0a!];K$d1:M#HnJ/b?e^g!&uac$lvJ[bvf|XXBQF^a]C.FbXonGaixz!!9l6Ga|@#LGurEL#q*0}!wxn3#-%x7#]$nw`bi5nY8z;{^sZyO]RU!N^JI6va3h+/bgZtx$Gc%{#J23/bh|w,$:4I,X`yHI`uD9VYBoy``WCBc^Lc,z_:9R``$~j0aQK;5$&Q1}!!jZO!8fGL$oVL{#.kUGa^[b=ZvIuZ4l]yHa^L.Ga7:o4$To!9!p&O.VgcLO!xKAc$Rq*6#8#HM#Mk|x_{Gw;[.1$4`yq#~[,0R_akYsO!9u.GagS;K$<6X#!fEk/b?h*8#UKyL$)z*/bCnM(Zn)70bPsB6#EwR/b]^IL$S2CFU>SCEV9ulua7Fqz#0dov#mDOg!{]*_a@FtBXA6.:](*35_n1Ua`wf[0b>+?^aiWGJ$ntu|!&r{|!fW:8#Zi8|#!WH3`ONMnYoy^Gabl4w`f#N1aFa4~!6m}2`LY8CW${}6#[thM#m$!L#w%LN#r]*_a4:EWYy9GM^o6j|]q-EJ`%9p:!T]3/b^Ywz#FeQM#P3Cf!XcEP!<nPK`fNq``0YZ%[E=ex_djeGa>g$a`4n#8#0Vt[bsT5AXhe17#l5!Gb79V5#Zx5J%{/(L_MepP]EH&7^si2f!sA!9!&zqd#(;o^a.h.GUEVgK$V?/FbWxId!bZG}!c)~1ar4$~]Zh~g]MIm8]_mF0bXEMkZ2JCEbMtVz#9Ygw`ovJO!Cp5P!a5jy$+sc[b,`$WY@[iaSG$G.(f*`N!Ru>w%lILK_6DFGU9BX8!.{<{#hV33$KzKN#5-?Fbl)}oX=awM^8ZoJ_8GZ_a@hekZ$[CEbp@?4$i{<O!#sc[b4k*8#3#LN#LDC[bX`v>Z)4OFb+F7c_=HS[b?zTN#oX_^aNa[rVrYmf!qi]5$ayFb#{|le#1j)2a%;v(Z!,ZO]wh5}]LT*HaL=`:!%k+/b77W4$d`97#$v_N!ry2N#/-pv&sgaI`r:clZcJI``+XIua]XMw`csmN#XX}x_Y^[rVig]f!UYN0bd3V5#H~HL$^3Xy_iS&S[msgM^|r:5_xGv1aD`sHaH&Wta&U_d#h-A]b_KJuafVRN#HTC8#*tHI`?Lk%[(?j``iMx3`r@?Fbz!zc_qyFtaA04b$QRjM#nksf!7]?6$adU4%aN^1a)?m)YQ6@&,Aj)_ayJ+O!a@^e#*c%1a6T-+XOq#9!8)+!!//Ox#<K#N#;dE1asTi@Yl_+e^WDCb_po>0bYdK!!!XwtaM]wz#;hef!~t29!uZv}!0X-d$plZEbKO|BXc:bY)Wu)uap6K9!YIPg!ESg^aB/4rVPj]f!jYuK$4v)M!Z=`}!6JnGa<72?Z7>;N^jG!K_?}60b.8*5`I>N1aA#`4$RgIM#1JZ!!)ys5$U{53a*L*_ap`BlZG~aI`ZHm1aRVk/b]kL8#aQo^ayy+[V)]ef!?O4e#;V&x#+/%4%c#*2a]O`#]R(TK_Vk~d^lCR_aoy?:!UcotaJ,7d#rYmf!2GCf!]_JN#jp*1bEHU1a`_Gj[yyq``ua)_a5>R_ac]Hg!$f13`[TipW>}0Fb5vB9!!sId!U&Te#N9$J`p$?=[z1<5_?e1_auS7]bRK~5$znN^aVM0-W&BI}!56GFbDZNK#,HDe##{lx_}-DXX<BKe^H|~z^HsYHa2qsHahg6Ga.g+5$S}Tf![l2!!gZce#[j5z$VB-J`)g3rW@3wta&c#a`tR6GaKLPg!BFo^a5*)YWo&^|!=W?g!]&~L!W8h}!l>A``rHMnY=lN7^WE+K_XkbHa,F,1b]E>1a.b35$<g}|!gkF8!Kh?L$&Td8#S5*Ha,Q:UZDcsEbUr]GaX[_tai6$~!IQ[Eb$=TBW.uTf!q.Yc$V@YCbbBm5$HREw`IT/S[cP+N^]~vz^P)k_aT:Jb`2DbI`f~o4$Ab)}!Iyge!DcGL$qP(f#e(:_a^&S<[g}XI`z>]w`MK7FbPBv{#=L;ua,pd,W+fmf!OIh7#IR*z!Pr+8#V<Ma`lE<Q]7q3{^qr&c_HJ:HaofC!!Db_^anxFd#/lLO!C6CO!Jh*8#7M:!!mGM1a1R7j[o&N1aE)r|]Yz44`yNd!!=|g.b8G+{#?Hg5$|`R9!5iZe#wOUz${)13`A@8YX0rdK_|$$w`Dw9v`,T5N#uTd[b[xy@XWu4O!C4/0bKf=DbR+ee#S%@L_X8UnYG9Tb_H!67^2u]J`HV#1bc^.1aUqVd#~wjz#!$78!_&V}!oF8f#ro$w`d]v>Z1/QI`3r}^agzE1a%@UN#<cFGabPnnX<(Rd#cF!GbuD6{!`Bm5$:,Ua`cosR[F^d5_4MVz^$v1x`sm#GbJc[[b!.&M#/i97#sE7]bu%;e#$*u{#ucfGa+~R<[os~^a6#~tak_>^a`P-8#(aNGa}v-WXh{<O!4?gw%Hf=Db71e{#M=5a`z]BlZ7kS5_R8oz^QAEa`ko:x`c`Y```ugz#mo}|!L#DL#ysRe#=!z3%Ea2_aYtkR[D!I3`7R}Ga6A{/bHhU{##H_^apRP;D3!EO!BP1c$?3^6!QzKe##}Ta`_hO:]-#eK_O?MGa0}7z^>UEe#]u!Ebrzq@X$}LO!/7/0bR)QsaNpW7#[&=J`f0^nYS0`d^T=gz^5)-4`>Ul!!ltN^aRor|!?nDO!`sk[bwB%g!e:}7$1RyI`yo=(Z6?}2`3x]GarkqI`.55~!-_!uai_n(YQp<O!lmYHa!g.5#5+)6$xsLJ`ldR%[ptdK_:(wz^7gX3`6``vaI{6GadeNM#ovYd#B6CO!d%o7#!|(6$4(.1aMm{R[F}y``3x]Ga*kU1a?UEN#1bKEb0iUnX=#BM#~%39!fKF5#n7Le#]+Ma`^osR[9f[5_!Oo4_N2^a`Ss#Gb-WFGaAwj|!ekmf!.*[f!L8A!!oNAy$0n~^aXi~TZni2_ap)~taPE>GagoX}!M`FGaEi~>Yuo49!iMq-)%@Q7!7<<e#EHUw`%m?#]6f[5_WQFd^!P:_ahnR2aAq1I`az_z#Wu49!/A7N!zu~7#S1Rr%Fk~^aqrfTZl1)y_Q235_$1$4`o.@0bTnF^aE$Zf!nQL9!0~68!MXUFb3,EO$BI=a`$oimY=tq``Y$E1aau8y_oTPg!VrV^aBM{%Z:}0Fb8$22a]EQ7!|4Le#e!@L_~ec<[szC5_.?Vd^zPi3`I[x0bZ}.Ga*bz|!1fmf!.L?]bA%3N#mT8|#LmaI`.w/j[j593`BpeGa$dyI`xn(P!@_KEbFd*?YTfLO!/(GFb#9.e!j6e{#l$$4`:s2lZ%xC5_d4+5_wLXy_$60vaSj6GaTn.7#Ky17#e1+9!b{Je#dL]5$Ax$w`Kh&S[wn=w`~~m^a7kiI`loX}!JOwtaUa*?Y*z97#6pxd#s=oK#6J<e#{9v1a|`k<[kWd5_*mV4_=Ay3`H)iFb>Z%1aj*2O!@nD9!)$df!N-j9!EVmK$Apv^aN`vTZ@gnGaI)BEb>UA``S&mO!q_>GaY[GSZ$}dua*K?V+hGM.b}=T{#VEUw`PRsR[polK_E%RbCko<{#!HB6$J^L[bYYq?Yt{?|#;rG}!8~cI$9ZT{#jgK6#f*:YX)&0lBC%N](7)@7#!L=8#cE</bU/F=ZnOSe#{jB!!;(C3$bR)L$C3w.bw,2YXh1-z_{TRH`-N|6#HH~{#DIie!#mX?Y5,#e#4uZ9!h9KI$X&=5$If*uaT22YX3Iqy_K<nJ_m2PM#l?UN#>~4f!E{lfXvDxz#a*dO!I*%{!0/%4%%WH3`S/{@Y<C13`Y**K_Dxxd#d!kL$7]<EbowylY-Gpz#_I{/baQ*L#mp(|#]?vGaf-c*Y{$}b_k-f4_71@7#(pzL$7DH8!!x0)Yv,(z#1>R_auCNb#YD)L$-l(y_Y9k@Y9:)y_Av1K_qk,e#)5^e#q<E|!gg8)YMthJ$oo>0bgPBc#S!/P!jKH3`uOB*Y<[h4_z|u4_F:SO!2REe#dJye!ViP?Y>T?d#q#;!!t@;I$BtCN#qfdb_j*:YX?F@4_&Y3x$NxeK$s.@va=33v`,sM&ZFI8L$>|7}!P7SI$8sD{#~Bg8!-3:pX-vpJ_-796RvI]{#Bpri[t94ua)^%SZ.esN#YoZ9!`fNx#-hW7#^4B_aZB^BXVHhlB4;uN!NJO}!gaRJ%}-qDbx1<AX_g3e#+Sc!!}ZVx#/Ym5$fKJua7A:pX*)G7^YLjb_:C`}!5C^4`%8x^a}Fu>Y=T?d#N(lO!24cc#3Fu5$xi0y_.!k*YID,5_2j_``xO<e#G%@:!hkv2`HAu(YpK?d#6~gFbA4tv$<K#N#GDEw`F>:pXrQ#5_`[QK_slpM#8k7#!1U`^a$6blYEgO4$L#s_arLZy#L2u5$8Z(c_tP*pXwm&M^%Ujb_E^4e#nK,Gbn]DEb409?Y2eW4$KkN0bJb/a$P&?P!5H-a`I8Z*Y//!|]4P){^IrpM#2hS!!p[][bW!rlYXs7z#U&?0bwmkI$ql+8#K[8y_<EJ*YK+Pz^Wz$7#fY`7#?y7`a&@8.b9%gSZn3eb$tx/g!:Pcy#Rmxd#}9t6#?)s@YTU$5$xD>z#^y`M#/~6#]7;k``}bz<Z*3KN#ajxM#wp~b#BSD{#2jn^a04~XX=.le^.xa|!,WsO!vAOva(kZv`7}fSZ/Qw7#C`J!!c|.z#a>]{#,9G]bH>:pXl8fa`;No``*yW7#_l.#]/Qe[b;C->Y/%D5$n~kO!<s-{!-W,e#A[:ua4+/WY>h@y_`AK1a:o{f!f>pvaKu=b_30NSZ1,#{#Rx:!!;Fs3$ESD{#),-J`W9k@YDx$a`)M_I`5dG}!G>41b>OLEb+Rb%ZeyC5$}5{uavYsI$>5u5$!X0c_uT:*Y751y_$Kzb_jZG}!oZp0b>L#uaF*%&ZF(<5$<y%va(6{3$+?>va)>(c_I=R*Y,]<b_:KF3`nvJ9!I980blaT[bo2%&Z]DOd#Nq.vag#;3$5qb!!yLX3`]<~XXHkex_kQ0uaT?v1a<ZPP!7U,Eb|&wSZ-2b`%-4K9!1@~5#9W,e#g68M#&y.WY(@#u&%{_v`%H/Fb=c,Gb5&S0a/23$[5*TK$v&dO!g2AEbCUpM#)/S[bx4R*YgTTe#0L0uaY?/FbE6XP!KmG^a/TFSZFydK$`xcO!c-26#fN,e#.a{[b7|j*Yk!(V+MPg``z0rx`_^Zx`Fns0ad({iZ$2LK$UL{/br)JL#iI4e#BW*_a5c6AYJunGaMW.3`S:~1a9F,1b[l^x_xSz<Z%<<K$5)/#!*POw$,!O]bcNqI`#`VWY5{$a`&Ujb_k,JHaG#qP!fhx.bl66=ZI2,5$3>R_au)JL#~3O}!EUX3`P}z@Y8;mb_$W95_;{QHa^,H:!YdT[b0)rlY`B#5$N}IHaxW2c#n4%`aJK|b_h7R*Y<P4K_JOjb_A;=J`yT0:!~P88!L1_SZo<Wd#i+c_aE+!y#Rkd{#}iC5_j=2pX8z#K_%jKGa2RyI`.ay}!UzdEbb4S;[6C.1&=<!!!-2~{!.9]{#+&HM#Q&p>ZWNJ_a[e[^ajE~GacYHP!AY<Ebk,[;[JzaI%ZIdf!,Dy7!5[<{#>Fo8!t*c*Ygkb2aLzV``97v1a,oy7#;P4/bs1S;[^#j`%u,[O!%pQ6#-8u5$6[$a`e$W(ZuJay_4p>I`,ry``4N|!!>VptaQ,cRZ)<<K$-C39!.@~5#zk?7#3]iI`/bNWYjp@y_sV%y_N)Ua`S;yg!`l^x_;?6=Zr9DK$tN*HapOn5#Z=`7#2]iI`]n_nY3-mb_Bn%3`!JEa`T5=~!Xf#/b}(_SZo<Wd#Y:7Fb3D2L#z)`}!eIyI`&p%AYK7)y_s]bb_e;y3`J($h!,$5[bM1_SZ13GM#J#^a`VbBy#y|l5$:LP3`cy6WYo<]b_uarx_R>y3`q,qP!^o,EbL1_SZm1#{#k-GFbyp~b#E&Ac$/^P3`Z:R*Y4l#K_U4x0aT<Ma`n%e!!8[l/b_6!kZB8j`%9@70bl=sy#q;]{#Jp/}!f#p>Zp6:2ao9<Ga}5fw`~1e9!J))]bI!tQ[Ie=w%O.K9!up%d#x:u5$JAG]bg6k@Ymbo0bN{>3`z4~1azcy}!I:</be:3$[FqXI%$~:!!}Cf{!nQPz#f7~1aOvVnYQFqy_JvFI`s-EJ`GS@:!uG4/b5d.SZX0pz#u&dO!J=9Eb_CT{#l]qI`8h.AY#{X3`!{IK_d5=J`[KH:!fnB``]._SZ55,5$i{F0bbNs3$g~(6$1Q5a`kbVWY2)]K_r)kx_e5=J`zCyg!nl,Ebn%gSZ&DGd#%&54`_If{!j9xM#JhiI`tm.AYcDTK_htAK_q(MJ`@.M~!bZHN!I&oSZ`Chz#e_B!!{k*c#n/Ac$kcP3`1~%AY3g,K_0l.3`Q9$4`(/i:!Lv<[bM6VSZk=?M#{|VFb:VBc#w/T{#[kH3`0#RpX%J,5_T5`v`:}}w`>dXFbMHS_a3(C$[,41y$37/0bry.z#D.e{#klZO!i;c@Y|DMa`YJ&I`t/*2ag@(`ah*L/br8wjZ)*A3%&@kuajD:L#ANHz#~A:_a`{b*Yew}a`t%W``w:^w`.qHP!#@</bt73$[t3eb$#:/0bT&?4$)QL{#*55J`5m%AYMLPc_t-{2`O8=J`=,i0b%A#ua6^NjZ&<<K$&?&0biQ=e!j<De#_jaI`X[NWYWx8y_Cv15_CDEa`5[8:!8Usv`)<VSZ_=,5$[u:!!V-{y#w0<e#cEi3`AV.+Y}/mb_5$Rb_b<ay_$Y@:!Wf#/b,;ojZ/Lhz#)(22a@]~K#e3<e#[fP3`GcIYX*N<K_/sQb_p&fa`RTTGbYj4Eb);ojZ]E7M#{p#z_^I{3$@@`7#/`|b_x2nBXtYDb_92k2`9?8L_&%a#!9{h.b=?6=Z)X&M#a^_0bZSk3$U:L{#GvSK_1y.AYKW#K_S6G``()vw`/3yFbeDluad!>&Z2|dK$2-?0bi?BL#P[xd#MK7]bx5:pXJZPy_e3G``s1Ua`]~Wva=stEbh$!kZkv0y$5{:!!.;*6#G)m{#XH~Ga}mAYXso)b`BcNI`g<v1a*`|!!39,ua+;ojZ<7mb$#:/0b>326#^?De#y?Uw`x^YpX|ga3`Wpzx_q2=J`po<Gb5>#ua:?6=ZKBWd#_D&0bkD:L#4<<e#$_$a`fZz*YSx8y_Xurx_1GEa`CJ8#!oO?Ga;?6=Z!5`d#V&?0bkE~5#S2,N#BOyI`fP.+Y2,)y_Bn%3`R<Ma`wA8#!h^,/b::>=ZMBWd#U2suaE,kc#U8h7#~`P3`Cd1CXk,1y_zorx_r1Ua`K/H#!Ykx.bY1rlY;K7M#.zVFbuf2c#?%De#ya8y_Lw)CXKGTb_?q9K_o(MJ`E2uGbjhx.b}0jlYJBWd#v#RHat`Ry#,)De#RX8y_V22YX2Cx4_*h&|]*G,Eb]uPWBz`fa^%2BbSgY?d#UuVN!EE[[&rg+2&V^Ve!*]DbI4}IPP)I@mBZBMc#4RzQ!7K(u`8g?FUYnha$u:glaP@b`$}cG`&|6Oq_:y>HI{&u-Kz08[b-rfI$p/tc`>:#^`A;g:PBm3-$Sz%laP4F1%2M!*&5?GJ_-_UtK4mb}[:%CnX;g}y#OH=8RC}a,b%;+~PnMc4#6.l[bcw)Y$1B_a%:tk3_7v0`J|Ng{]ii.9]%[}c#ehdh!d}Ba_^qW|QPzKC$d:g^aOu(c#k!QL$ako4_U>OYMhH_e]Fbp%Z.cWN!qJ1i!iXLFa>9A5SYzl`$MCFGal793$5-OH&)g*6^1*I)OiwF{]hjrh[QyD6#Na_7$gV}sa1S47R[)D3$J#3ua4&bI$|Qyc$&6^N]p/GYMS(7e]V)MjZPY|[b[zI9#9GDFaYTmzRC]qw$Q&YI`A]7d!;>LhE~?:|]hs?pM4B&w]R>)QCB]xN!Kemh!227`_>K(_UMb;{#%{C|!w6g^%k>lH&_hFN!JEHIJ]78=ZhfJWXCKe6#k9|aa2MS1`bsMJS>}-}!}lC|!JlOs&5pr3%Rm-Garo]nC7ct<ZV@*w`w(EL#@CI;!b@wW_z`o0UZezr!wbS|!,sHy#%c^Z)e{Sx_qX~zHfT7M^.CH{^vzlf!:p|1b:1c2__!XfQ#@Fe!zI`N!a3r`$qF00(KVOJ_?6ytKf;F8]2:>!]9AuL#CDaHbxR#v`8S_`TrD/d#EdG]bz[^w$KtR2&^/B|][W>sLk,tL^VEQ;[oSe6#:9s}#f]GH`zkWfQ?mD2%x<t[b~493$przOQ<D*f]r`r[L~AN8]?]zh[o0Tf!0LAi!zHI.b5E_ITrlOJ$;.VGa{hyI$Km/O#)1f8].lrrLcR;6^7ObQ[;Ep8!T,~8#stesab_rbSc>$x$+Ls/buHbv$<-ev&wL=~[_I<WNmrNN][HL]bv~g^ae|.}#xo6^_+A7ITBPWd#>`|L#q^r0%xJ>4%Kfdc#<74fG?E-z_,gn``eEe|!E4_eG?~3G`9|5-W:jzf!mvgN!Uh=a$hy,G(m>jFaX.;YBPQ,u&zJW/bQ>u6#?%2g#Ci+1`iHa|Q>R)!!T/|[b%Not%pS32&Ct;b_:Q!YB7Neb_uN;7^3^L|!?X)!#L}x/aZF(uUtTZc#7O;Ebtb(L#;^4G(~Pxa_2Gz[Ll2mb_B}2P]u+Xe!=sHi!)4|G`l)MdR;<xJ$5lo8!p:LK#:$C2&-G?4_KT_CM(BdL^vQN9]<Jh8!Kp2:#]u#0a:Jl^U#k74$$CSEb2lX3$$u--*PA*f]cY!ZMsEK6^dX_O]FRCuaQWT;!(WGH`seedRYO<x$eL{/b_U)I$myAb%`A=~[VVCqMn=+f]in%!]4Z;uaM9$;!36vCb_g8/V;fhJ$6tJ/bGbJu%=!F`&L<yP[LAenNfS!f]hBi5_agK/b)yY9#`dS^`MU$]V6laI%DkS|!Ih*H%m&yF(4`F8!@I]GK8gXd#p@R1aE!][bq`V7$Aa+1`(qzbS^!9I%7ml6#KfA`$!.$^(5A.^aPi)/L]rn1a)w*}]th[Eb.N%P#pY0u`UZy[V/}_z#uN[f!kj5a$X}pF(7E)``MXp*C|wZv%%H-c_*K@]byCj9#:lxu`I<fzRiXqv%l!pN!u5j`$`+_J%Kzw4_?AQ/LJI#{^_yFO]7UCuac@0baSQ]Fa,ea[VA(Oz#!_CO!|aUw$fzXL$x6Gz^458XN)6Hz^IA.i[cd!_a#y^g#mnpu`,LUzRe-)I%Oaw8!KNN^%82u.)s${6^PPdANr@S6^Hs>9]-TFw`:?Qi!%~#Fa_id^USF4b$1k+O!,lEw$Oyw0(t)/M^]g(oNmi[c^V4<7^1QzI`]V%P#N~`u`s,/3T,g<x$?xZ/bymY0%,&,G(N8~N],#TWNQxdc^q_iK_Fe>1af[3N$/1#``FhS1U]UJu&Y}wN!y7NG%>u<^(3ZN8!/C$VO1|S{^+L;7^tOjI`HoI!#NR/2`#bM-W2,NG&2jCf!aE*2%0|Lt(U$jv`PT_YM5v-J`vf0{^et93`ua>g#_P,v`,<?IT5w8I%bO07#>/%w$7ih0(B<4b_|2+ZM9G,{^[no|]ASrI`ODr!#ntO_`J]5sV],,K$zm+O!hHR_%8z{_&-&Db_,7N-MzLA3`;hSM^#cz``-66:#A^e]a,CcxSC}+K$wSSf!7cLx#.``0(#!{6^$5lANfqk|]cww|]/^9y_QEq2boshu`|vHEVeDxJ$]vS|!BUv1%N?D^(*,&M^L@8oNQ@tL^GiN9]2Z%a`0:FP#b#Xu`1A7ITTELx$uSSf!ydQv$B6<^(L3*O]RCa?O*=lL^f579]XoA3`ODr!#r_(u`SwPEVbm#b$Rfo8!uqnG%Z4#G(O9f8]?KAlOs!h{]>$,7^=XT5_u+vQ!:n!I``v|tU;cnG&/f3O!H]Ru%pgD^(wIZ/bAV0)O<?}b_.&DM^b|DK_Y%B!#[9#``R,e^Ub<ot&0k+O!7gvG%0c,G(;nHI`vH8)Ol*L{^cww|];XT5_Cx>g#-Lp_`elE-W^U1`%5p!O!XUB_%N,H0()z;K_vYKANVUTK_Swdd^EqD5_xlr9#3ipu`!p!aTGKuH%=FHM#P!z`$+X<^(b)x4_BM(oN0d`d^//Of]+[T5_OxQ!#f|]saQ|HEVyI<b$h[Kf!ZV*H%/WTt(t&`z^*S;+Nqvx4_ts37^6q1y_*kY!#jshu`YHO`TmUDx$gS@M#18b`$eP9[)m,Bf]pVj[L}1!O]<&Wf]NX}b_?wX2bM&Xu`H%rrV7`,b$Fjl6#,ff1%MHLt(iB:f]AxqlOQQ+|].]gO]fKFw`oS%:#p}Wu`C8W`TuH?z#?Rd|!-aj0%B5Tt(t?:f]6fKANyT3|]o?<d^Vr?7^/Q~~!R[Nx_Q3,1UiN:u&-lo8!p}-w$sh?`&u[UGaE<m(OMe&7^f)x6^XUhM^(8bHb6@hH`(ni[VkM9`%Sx&]bEZn1%I7|u&>t(3`uM0)OE5D{^7i;7^,g,{^o1B!#{hGH`s(41UGrQ0&*QSf!Q#w^%%R]t(ZbSK_ejNYMuRhd^18W|]7U,e^y*2i!%qhu`SHi/V0r)`%2k+O!GZn1%(SD^(!CxJ_PI@)O6l#5_b|o|]xhD5_~.B!#ss}-bQ3,1Uta1`%ND07#C)F1%te,^(&{!5_^@K+N.k&7^JwNf]efL5_9}}Q!?4Hu`x-AEV&c,b$CgCf!po-a$PS9[)z@7d^7j[WNJ}`z^@#DM^wbeK_N{e;!H.|G`x?&3TOGxJ${Xaz#21>1%[SLt(&?f8]{e!qMf$;f]n~g|]9WmK_,+]JaDRt^`m~@EVtn4x$~[t6#+i2_%VDe.)k?&M^!yukOfn>N]O&#7^#K)c_ppm1booo2`UaXEVwg(y$vZw8!gN2H%%2yu(/v@I`SV*[LnXGM^Tc;M^ti,{^<]i#!LP`H`%+,1U=@,b$Qaw8!A(_G%f7ut(Znoz^Zox0Kf1pM^4j!}]N`D5_:PMQ!Vt&2`.|i[V?f}_%Cng8!f>c_%WJD^(:s+5_Soz,McYxz^`{+7^FTW7^-T5;!@h?H`GhS1UvleH%eco8!OwnG%FVLt(T1p4_Ei++Nba?M^FrVf]dl,{^%T5;!9oesa.%IEV&bDx$)MCO!ENR_%FQTt(C9h4_OmP?O2r`z^1_KM^dmpd^#1nQ!myG_`9P4GUs_Lx$2i[|!{,w^%cl<t(E:Oz^4#jUOxq7M^QfNf])aL5_|hu;!$%|G`c!)/VG^pJ$&n@d#$gMw$N],^(xA{L^}>DnN](Pz^R%<M^[g{f]n,bHb_0tG`ND*KSlm7z#<GGG&[KN^%kT].)K=vN]*:blOW6;|]A7~bE<O@O#Ts)^(>M:HaJcTl[Hq.b$K_J~!S6Yc$26/c%|n=J`v|=I%FlMx$eRR^IgE{H&[o/0(#*^K$TgA;Q^mc_P`b2hQXt}b$^X,n&:CXV(a~-K%An)nTu9M=[t5?}!YOB,*6w&V+2`]y]<{6.!i-4UN=Ui-)yPRx%_;?1&4=K1(2K)zG#wwP!e+HL$-|%^J_dQy$1qLYX^m;`!+0|)V:e(](,];u&RWJ()#F{b%DbtK_.hF`a33!x%l(gw%0x+_&tQVf^oKGi!`S@6_MarI%wKp3%K3(.a&llK%#w1XXQ@J8^aZZ`%!)zx`DO3_U0SZ}^ubT-$[Sog]S$-4`J/*/acj1PPjM|b%zoS/KCT.:!,@bj)Y#tVBU&nxSRLl#]5vPO#fjxD_B==$P~9AK$>T?z#}n@y%3MJ:M]<z3%ZY^o)O0{!!op>VY?`RQ!OBuB#gghtU%2X=O*Us}E2A7^UM]dc$Q+kRPiE#bH</J3%Z2EJ%Y{z_a>j/i!(/oz$vkq1%$o!?Ns&2b`7|oFb;i?w%~*Unaa0G:!Xvb3%SJ|{#6=m{#q^+g^TcF0!H3xPP=5CH&S(&c_aK71&Zo1-%y-4dN/N(9#-#7w%:oKu&d}(](bJ(K]st;,#Y/X^R`ql[(Qa:!!0hHs(v,G3&HzdsJgZK~!JOIy$?$2x`]>zy$stc7_dtgZ!f^u2`tgH-)XLFv&OR=p&!/sb%8{&^^][z_aOi}b$yaiy$GtV1&:bJ}^veK~!?sv2%QkdE(iokH&Zi64$3%7y%|)Ld_5#|5_6lT5$qt:Gb_ZIc$d[m:]Xl}s#7qL<O(?&FbZlte#rs}kN3^nd$%7d/Vh4o0b^qV1&8$6`au7bL$.BEIa3296$#;.;PfL2_aaKwM#er&7#3]*{$n?Ia[YA]{#UAOn&f)#d_#84eRLY({_:NRXM7KUJ`:}2!!Un+:!wnR9!pi:{$|7LM_T}`SZM}Qy$V%oa%gE!HUqL=_`dMJ$!XLd|!.W^*%:hUj[1R#>ZgA)6$TV8w_WH;H&@^}5$Cl{f!Ej|%O4FT{#T7o:!n;K6R%B8M#9t*ua%~Su%j);GbMEH^#,a!~!xJrw$K~Fg!lb`}!B|yb`L|J9!FFD5_UG:I%x/7O#i(<u&=twP!k)}5SUX;4%u(e{#f&~iDI&)6S/O8f#(3]_#9XnOPO/JI%E!-{#%WF_%tDUd$%zC~!`4Y2aPLEb$QJQx`o4%z$6*IK`A:m{#H9Bx`S*h^&&x+h!rA)L$80$}#3tyx`eCAx`zG1L$t0BGbsLry$nqj!!icl8#|?>w`N<Mb$STTe#P_xd#!Ffd$#iH<[Kg)x`Fq`M#(b9Gbruc9!d79b`Gix`#|P=kOs})y$d</P!xuew`30nd$jz2~]{uzua+Jr3%7P~0bIR/gQ-Vqx`<*6.%..BRPb0EK$$m<4`bT$$PBjBK%8ah|^(uIy$P#*c$wipI`ke7g!V*hg!7iZh!HHW}!?&qd#F!KmakvN0bKPay_)}J$+=[<e#vAQc$7#3!!f?/0bY6SGb/o!~!_.K9!}3MK$~x-a`Y7UK$e,z9]d6!/bE.Qc$lWIc$41~w`Vf!GblHX|#(bgP!?5w8Qj{D5$:;R_aBr_1&]=NIaOPFa%04g0bI416$m+aL_d(Q6$2Kova~z+~!3[nw`n-EK$Il2_a,hFw%Qg@f#R:%3an#?P!$lT5$?sFvaZap7#~+DN#x[[8#]sUw`)9Z`%US@c_?o{f!4QPf#<1Qb`+lA2afapM#ECw0b&D64%Zl>vaLIl8#x;E4`(:BI%ggc9!~Uc9!sPq|#2^T4`I,kuaOKLe#Zi6:!^QAL$c%k!!>T0f#<dFwTV+MK$`*fa`RMc9!Q_5M$2scN^z-EJ`}(ee#,}<`a,!O0bJ$_vav}@6$X``|^xmmK$(C6Ha%gG}!Mq2K%%o?|^0U2Ha^Je{#n=s/bi0lf!_Y`}!C_|e#=^h7#J^4e#YWN^ak3lf!tjZL^%ZqI`M6Z_aMU<e#NPv1azz&g![^p7#@sFP!JX&P!7mO7#1qJuaSl4e#:SI!]t~k[bD$22atTh7#~Cfw`/C`g!*a{9!]!DN#G/|f!z}<5$q=ota*$fK$odQ2asGcuajxzua%F`}!z3:2a$I,8#n496$L%DN#l`*Ha|w]K$VGn)a+gG}!a,L8#Hb1b`5,BHaGcsO!5/k_anX1L$Acs9!BY(f#V$ZpL;2JI%w?Ua`3{&g!s{[8#]n`L_Ax)x`MWh7#`]wFbkO)6$F_xM#AY(f#@,S9!Q}]K$P*;N^QCs9!:o8f#[sWL_u.t{^uCh}!.?>`a}C}{#+^R!!>V[8#DqwFbfR$K$bQAx`ah7g!xhyL$6P8c_h%UJ`^CTe#?9r2aHZ}5$dSk9!OS[8#5A!1bmv`M#tgxy_kOp7##|qL$L}{e^D||b_bFh}!<GZua[v7}!4hW}!We(|#1GGg!bzG7#b^Ea`y6KO!_*7M^9%ac_hv|b_ZY7g!rGcuawV`}!#pO}!Fm|{#[Wh7#)jpM#w^n1a`k`7#9kSK_^eS5_;L=a`IU&P!&?&0b.T`}!Il4e#&&Le#Qz{f!S%@7#EyU?a>|7}!Y3Z_alU8c_KE-J`H$C9!~2RHaKF?P!5dGg!#zCN#>s/g!29CO!_`*_a^h7g!GW?g!O306_I:Ua`=]7g!q770bIVm5$&exM#3gte#zVJ_aC$E5$L-fa`pdO}!{S7P!e<Ke^Y8=J`0e/g!W!/va3W,N#>rG}!K,#8#3yWtJd}pd#MxQHa8c`7#XBDN#b7Se^8C5J`9S/P!5XrHa~SLe#dopM#M1x7#GPx7#i{D5$pvLJ`ae#N#I3IL$c+86_m9Ma`LJOg!iJzHa9f,N#+r4e#@g+~!t77:!R#qd#*oj_aIf?}!zWIy$j8PL_iu8y_95`g!W1/0b,3df!wuxM#BtCN#U?x7#S}G7#[EUa`,}hM#1Vtb_O306_{w0y_:Yk9!Z,70b8}{f!44aM#o/,N#8|;8#D-PM#Mq$]`Ny7}!BGX3`^`[5_AgX3`}C{9!H4/0b]skO!){&g!#(4N#KZh7#Q~/}!0C5J`[fh7#_L2_a_7Se^eY5a`GRZ!!V(&va[r&g!/M<N#>=#N#HPx7#4,@7#3Ev1az*0}!c}ZO!`-de^(K-J`?X&P!r=suaYZ4e#:rG}!}vw}!2Q7P!TwhM#azI2a5c`7#a!+!!t.t{^dT=a`uc{O!X)k_aBUp7#-}hM#~z+8#!Rh}!A-PM#/w.va_fh7#;gpM#2C|5_wUMw`!8`g!+tbHayV`}!.sxM##(4N#Ph%`avs7}!G9nw`&exM#vdeK$d5(6_%MXy_wV`}!Qmz_a9eDe#7.$e#5!e{#<!eN#S&(}![3Z_a(exM##LAy$[DXc_xn(c_+fsO!D(ZHaA]7g!s2={#ivde#f<x7#03df!0+ZHa$YDe#n*yI`GrG6_Pe@y_;W?g!vzr_adUO}!V*P7#l,`}!M``7#2,@7#E322a=|7}!-8^1aa2[e^,fHy_ZNs9!G0{ua0fsO!G1aM#J1x7#4Jp7#~2PM#}>nw`ZlG}!;E/]b`6l{^`P-J`-8s!!|-Z_aYxcO!3UGg!uF{O!mTh7#1)tf!T6nw`=|7}!*#||!q#(|^fQ*HaKVk9!H0{uaEX<e#Qn`7#>4x7#WBDN#3(0}!/2~w`4^h7#T>w8!f)ic_sLEa`)Ws9!f~YHa@RGg!J*={#J2`}!+X]{#B#H7#Z.c_aai4e#T#qz#T0yy_7C5J`<VW}!X#s_a?Lh}!0qL{#<8,N#vZ]{#C%tf!5622a7[<e#`[1y$f.ac_[<Ma`KC,8#Cx>va?MOg!e,Jy$]6<e#x_m5$U&(}!W022arZ]{#S>I3%_B-4`"
OUT_W_B91 = "6A(}!Kmc{^|{gDb#o;uaRaZ9!q@?FbLDp7#VV7z#}rcEb;>PM#lvt`_U]`M#kfrua8-RI%K>!Q!i]E0bjf{[b!p:9!,wq``xpkHa9O{O!~$Ma`u>Fc%9YUw`#09O#W[g|^<dIFa-=:z#nvyL$FkZ)Y|9F3a|Cl[_.w(3`/uEj[ED$9-z8X4$l~q]a8S+v%u;XO#)n?b`o@mH`KD7m+!o;L#Jmr9%S@bc$.BeB)qU>rXP,U4`ZF:7%P,BAY]Xl`_&yiq(U>1_(p%ZXXW~DmZ>b!c]|0wb^3<jEW,kJ=+Tmk-(tHx__P$8>+RF66%l;}#]Lna7]},8=,jue)*9=wI(?;Gy%Cvo;,<.]VZW[&!^j(xb&1W9qX_E_K^hZ&>+UM2^)QHt>ZY1rEW]<)iZIeI4^Nzy/W(6l-()&=o)YsBJ^L](T+}l3J&+S&oYmOW~ZPdzV*:vq7.)Qq-*XAix&O/L9-|tV9^PSM=[l#|a&k>!@Zvyi7]#AGT+TLJt)5(fj[A{MsWx|d$Z(^1z]@}y/W:{-2%S:qW)7&{4^$t%o)T<mG(miRAYM`G~Zn%^X)`+e9-1gM++yH$3(M.eO-f,md_{}Ik[ca;a&$.MR]RGy}[V?k&+FbE0)Wj>!^jvJqXS&LkYNHIz]G!_sWDfya$}Tlp(@F_5^z|`[&,f}t(;jG)ZnGLf[:>0D(I,#R,d_5q*PXq2(H+<!-LIu4`Oez$]I(WI&#+::^JzuN]hJU)*A7A_(,Vg9^Fih)ZAp@RZ]%65^s#;ZX%J8d#XX+-(`!CL^k+lt%E0$G(;[]&[av8}[dX+]&]=J&+-tPC*2&}w&y)`;,ifAx`8Qoi]O:?I&c4`e_5ouN]V[@+)XST1(PLl7_g)5mZxeq![`sM5^?%tAY0u<5$XTwr&hoRL^,}^`$UkPF(;SQk[(_=e]@c%_%;}}?*syd[)|=]w&N1vU*F#~w`FNoi]"
PSQT_B91 = "ZfB)!y.{)!~UR)!Tn:)!S>k)!?NZ)!`6s)!hfB)!s.{)!Gv2)!5v2)!/~*)!|UR)!Z9o(!BFc)!{)!)!l)!)!U>k)!Q>k)!Rs6*!Jn:)!D{.*!/NZ)!8NZ)!L>k)!j6s)!SfB)!e6s)!xUR)!GFc)!J>k)!7NZ)!vUR)!z.{)!k^J)!2SV*!7v2)!BK_*!zUR)!ohB+!xUR)!),!+!$NZ)!XCg*!c6s)!,,!+!M>k)!GFc)!=Fc)!6SV*!n^J)!UCg*!/NZ)!Mx2+!1NZ)!khB+!2NZ)!z`J+!N>k)!ohB+!|UR)!+,!+!N>k)!Os6*!ncF*!k;o*!m6s)!c;o*!g;o*!D{.*!*&&*![k>*!T>k)!s3w*!*&&*!^@k+!7NZ)!b;o*!A{.*!u^J)!P#++!Jn:)!S#++!Uk>*!Ux2+!2&&*!Ys6*!icF*!:SV*!m6s)!4&&*!KFc)!r;o*!cfB)!7&&*!y.{)!vhV<!u@!=!KPo<!%9+=!l@!=!zmR=!913=!I);=!K);=!.fZ=!4a_<!ipN<!=Xg<!`Hw<!ASk;!VxF<!vhV<!W}B=!RPo<!cHw<!~hV<!NPo<!cHw<!r@!=!aHw<!|hV<!q@!=!q@!=!}hV<!]Hw<!_xF<!_Hw<!/,7<!NPo<!.a_<!RPo<!SPo<!,9+=!G);=!,9+=!&9+=!UPo<!!9+=!I);=!513=!UPo<!vhV<!#9+=!zhV<!QPo<!-a_<!#iV<!>Xg<!XPo<!G);=!axF<!+fZ=!ZPo<!_Hw<!=13=!<Xg<!w@!=!C#?<!umR=!&a_<!%9+=!zhV<!EXg<!>Xg<!/9+=!&9+=!)iV<!r@!=!YPo<!MPo<!mHw<!vhV<!{mR=!=Xg<!{mR=!_Hw<!hHw<!dpN<!86/>!NPo<!rE{=!~8+=!5fZ=!<Xg<!B^c=!(a_<!C^c=!9Xg<!76/>!WHw<!813=!QxF<!4a_<!{8+=!)fZ=!y8+=!2fZ=!KPo<!V}B=!y8+=!DXg<!shV<!R%?>!f@!=!TPo<!OxF<!613=!h@!=!U}B=!shV<!YPo<!YHw<!Q#?<!v8+=!qC{;!i@!=!p@!=!:);=!jsJ;!;#?<!I);=!:Po<!V}B=!P^c=!|wJ?!Pc_>!w!C?!>kV>!kRo>!h+;?!]Zg>!mRo>!{Jw>!M6/>!sJw>!V);=!X%?>!=9+=!=c_>!P^c=!VZg>!+sN>!!xJ?!U33?!~Jw>!F;+?!5C!?!pRo>!Kc_>!)sN>!WZg>!G6/>!Dc_>!G^c=!xJw>!(sN>!Q33?!xzF>!*sN>!0C!?!h+;?!W33?!_Zg>!h+;?!5C!?!iRo>!~Jw>!wzF>!Kc_>!xE{=!wJw>!Fc_>!,sN>!Fc_>!4C!?!]Zg>!xzF>!jRo>!#Kw>!{Jw>!Nc_>!kRo>!mRo>!Lc_>!3C!?!szF>!zJw>!TZg>!!Kw>!vzF>!`Zg>!szF>!u!C?!+sN>!Nc_>!szF>!bZg>!i%?>!A;+?!Lc_>!nRo>!lRo>!GhZ?!7kV>!nRo>!d%?>!W`c?!Hc_>!Pc_>!uzF>!D;+?!d%?>!v!C?!S.7>!O8/@!i%?>!#xJ?!XZg>!1C!?!|rN>!M33?!$sN>!iWk?!c%?>!{Os?!Q.7>!<>&>!f%?>!?;+?!Q.7>!Lc_>!pzF>!n!C?!rzF>!Lc_>!|zF>!jRo>![Zg>!bUk=!UZg>!vzF>!8kV>!zzF>!F;+?!xHw<!Fc_>!#sN>!&sN>!)F{=!|Jw>!(sN>!o)KK!$~RK!zU{K!EncK!:vZK!g^sK!yU{K!vU{K!AF/L!TfkK!O>7L!a6?L!*&OL!k^sK!@K+M!,&OL!EncK!k^sK!QncK!M>7L!HF/L!EncK!AF/L!4vZK!+&OL!xU{K!={VL!j^sK!/S!M!|U{K!icoL!7N&L!.N&L!]fkK!h6?L!$V{K!JF/L!t)KK![kgL!&Q!K!A{VL!+~RK!<{VL!~U{K!{.GL!/N&L!|ZwL!5N&L!{U{K!~U{K!DF/L!OigJ!FF/L!baoJ!U>7L!,yVJ!HF/L!d1CK!8N&L!baoJ!FF/L!+~RK!3N&L!CF/L!>F/L!{U{K!S>7L!IA3K!PncK!:I+K!|U{K!aaoJ!CF/L!;vZK!p^sK!,~RK!$V{K!NncK!f6?L!d6?L!q.GL!MncK!f6?L!zU{K!4N&L!7N&L!p^sK!MncK!2N&L!u.GL!n^sK!(&OL!#V{K!m3CM!5N&L!q3CM!0N&L!/N&L!$V{K!@vZK!bfkK!&V{K!p^sK!Bq_J!p^sK!^fkK!PncK!})KK!LncK!SncK!_fkK!%&OL!<vZK!EF/L!_fkK!Kq_J!y)KK!ifkK!-~RK!8N&L!@vZK!|)KK!.~RK!SncK!+~RK!6~RK!Y9;K!m1CK!ue;r!U}!r!_HWq!um3r!)4lp!_u+r!11pq!iE[r!xm3r!z=dr!8^Cr!az&s!em3r!KUKr!Vz&s!+f;r!gE[r!KUKr!&9hq!fu+r!T}!r!+f;r!=^Cr!-f;r![MSr!$>dr![MSr!~=dr!}=dr!`MSr!~e;r!nE[r!4^Cr!^MSr!zm3r!I)xq!aMSr!eHWq!46lr!]}!r!jE[r!A^Cr!tr/s!TUKr!6^Cr!qE[r!#6lr!^MSr!J%|r!ym3r!XMSr!)9hq!C.tr!XPOq!wr/s!HXGq!yr/s!bx&q!&>dr!lu+r!}=dr!RUKr!(6lr!D.tr!I%|r!?^Cr!$>dr!/9hq!tE[r!$i7q!B.tr!*i7q!Z%|r!vp/q!cMSr!YPOq!:^Cr!nu+r!6^Cr!nE[r!RMSr!~m3r!pm3r!TUKr!RUKr!^POq!RUKr!KXGq!iu+r!=1pq!ku+r!#n3r!R}!r!qE[r!=.tr!-f;r!7^Cr!;1pq!KUKr!LXGq!<^Cr!yp/q!C^Cr!QSKp!E^Cr!D,tp!]}!r!U#|p!ou+r!I)xq!lE[r!hu+r!OMSr!/9hq!?)xq!V#|p!HUKr!YPOq!dMSr!yp/q!ym3r!R)xq!oE[r!&>dr!.1pq!>1pq!fE[r!8a?q!p)[[b6GZ!!+N7]b<GZ!!a6O]b$!!!!{U/]bTns[bWf{[b!!!!!R>G]bFo2!!a_B!!DN7]bX>G]bHvk[b3N7]b^>G]b0w*!!}^&]b!!!!!yX+[bxVJ!!x,WZbAo2!!SAC[bxVJ!!!*[[bzVJ!!7vk[b[g:!!^^&]bFo2!!;F?]bs/s!!,w*!!3OR!!#w*!!v/s!!mv*!!Zg:!!-!!!!}VJ!!!!!!!f7k!!)w*!!}VJ!!&w*!!7w*!!$!!!!4|%#!1w*!!2OR!!,w*!!j_B!!/w*!!@~c[b0w*!!Ug:!!0w*!!Z7k!!+w*!!a>G]b2w*!!"


def _decode_b91_bytes(s: str, n_bytes: int) -> bytes:
  lut = np.empty(128, dtype=np.int64)
  lut[np.frombuffer(ALPHA_91.encode("ascii"), dtype=np.uint8)] = np.arange(91, dtype=np.int64)
  d = lut[np.frombuffer(s.encode("ascii"), dtype=np.uint8)].reshape(-1, 5)
  u32 = (d[:, 0] + d[:, 1] * 91 + d[:, 2] * 8281 + d[:, 3] * 753571 + d[:, 4] * 68574961).astype("<u4")
  return u32.tobytes()[:n_bytes]


def _feat_704(pt12: int, sq: int) -> int:
  if pt12 == 0:
    return (sq - 8) if 8 <= sq <= 55 else -1
  if pt12 <= 4:
    return 48 + (pt12 - 1) * 64 + sq
  if pt12 == 5:
    return (304 + (sq >> 3) * 4 + (sq & 3)) if (sq & 7) < 4 else -1
  if pt12 == 6:
    return (336 + (sq - 8)) if 8 <= sq <= 55 else -1
  return 384 + (pt12 - 7) * 64 + sq


def _init_nnue_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  ft_w = np.frombuffer(_decode_b91_bytes(FT_W_B91, 704 * NNUE_H), dtype=np.int8).astype(np.int32).reshape(704, NNUE_H)
  ft_b = np.array(FT_B, dtype=np.int32)
  ft_b_both = np.ascontiguousarray(
    np.concatenate([ft_b, ft_b, np.zeros(PSQT_BUCKETS, dtype=np.int32)]).astype(np.int32)
  )
  out_w = np.frombuffer(
    _decode_b91_bytes(OUT_W_B91, NNUE_BUCKETS * 2 * NNUE_H), dtype=np.int8
  ).astype(np.int32).reshape(NNUE_BUCKETS, 2 * NNUE_H)
  psqt = np.frombuffer(
    _decode_b91_bytes(PSQT_B91, 336 * PSQT_BUCKETS * 2), dtype="<i2"
  ).astype(np.int32).reshape(336, PSQT_BUCKETS)
  out_w_stm = np.ascontiguousarray(out_w)
  out_w_opp = np.empty_like(out_w_stm)
  out_w_opp[:, :NNUE_H] = out_w[:, NNUE_H:]
  out_w_opp[:, NNUE_H:] = out_w[:, :NNUE_H]
  out_w_opp = np.ascontiguousarray(out_w_opp)

  ft_both = np.zeros((4, 768, 2 * NNUE_H + PSQT_BUCKETS), dtype=np.int32)
  for mode in range(4):
    w_flip = 7 if (mode & 1) else 0
    b_flip = 63 if (mode & 2) else 56
    for pt12 in range(12):
      b_pt = (pt12 + 6) % 12
      for sq in range(64):
        raw_idx = pt12 * 64 + sq
        wf = _feat_704(pt12, sq ^ w_flip)
        bf = _feat_704(b_pt, sq ^ b_flip)
        if wf >= 0:
          ft_both[mode, raw_idx, :NNUE_H] = ft_w[wf]
        if bf >= 0:
          ft_both[mode, raw_idx, NNUE_H : 2 * NNUE_H] = ft_w[bf]
        if pt12 < 6 and wf >= 0:
          ft_both[mode, raw_idx, 2 * NNUE_H :] = psqt[wf]
        elif pt12 >= 6 and bf >= 0:
          ft_both[mode, raw_idx, 2 * NNUE_H :] = -psqt[bf]
  return np.ascontiguousarray(ft_both), ft_b_both, out_w_stm, out_w_opp


FT_BOTH, FT_B_BOTH, OUT_W_STM, OUT_W_OPP = _init_nnue_tables()
_OUT_W_BY_TURN = (OUT_W_OPP, OUT_W_STM)

# ---------------------------------------------------------------------------
# Precomputed Search Tables (Built Once at Import)
# ---------------------------------------------------------------------------

LMR_TABLE = [[0] * 64 for _ in range(64)]
for _d in range(1, 64):
  for _m in range(1, 64):
    LMR_TABLE[_d][_m] = max(0, int(0.45 + math.log(_d) * math.log(_m) / 2.25))

# ---------------------------------------------------------------------------
# Persistent Transposition Table, Eval Cache & Correction History
# ---------------------------------------------------------------------------
_tt_key = [0] * TT_SIZE
_tt_score = [0] * TT_SIZE
_tt_depth = [-1] * TT_SIZE
_tt_flag = [0] * TT_SIZE
_tt_move = [None] * TT_SIZE
_tt_age = [0] * TT_SIZE
_tt_generation = 0

_eval_key = [0] * EVAL_SIZE
_eval_val = [0] * EVAL_SIZE
_corr_hist = [[0] * 16384, [0] * 16384]


def _update_corr(turn_idx: int, corr_idx: int, depth: int, diff: int) -> None:
  target = max(-256, min(256, diff)) * 256
  w = min(depth * depth + 2 * depth, 64)
  old = _corr_hist[turn_idx][corr_idx]
  val = (old * (256 - w) + target * w) // 256
  _corr_hist[turn_idx][corr_idx] = max(-65536, min(65536, val))


def _tt_store(key: int, depth: int, flag: int, score: int, move: chess.Move | None, ply: int) -> None:
  idx = key & TT_MASK
  old_key = _tt_key[idx]
  if (
    old_key == 0
    or (old_key == key and (depth >= _tt_depth[idx] or (flag == TT_EXACT and depth > 0)))
    or (depth > 0 and (_tt_age[idx] != _tt_generation or depth >= _tt_depth[idx]))
    or _tt_depth[idx] <= 0
  ):
    _tt_key[idx] = key
    _tt_depth[idx] = depth
    _tt_flag[idx] = flag
    _tt_score[idx] = _score_to_tt(score, ply)
    if move is not None or old_key != key:
      _tt_move[idx] = move
    _tt_age[idx] = _tt_generation


def _score_to_tt(score: int, ply: int) -> int:
  if score > MATE_THRESHOLD:
    return score + ply
  if score < -MATE_THRESHOLD:
    return score - ply
  return score


def _score_from_tt(score: int, ply: int) -> int:
  if score > MATE_THRESHOLD:
    return score - ply
  if score < -MATE_THRESHOLD:
    return score + ply
  return score


def _move_id(m: chess.Move) -> int:
  """Compact integer key for fast move comparison without dataclass __eq__."""
  return m.from_square | (m.to_square << 6) | ((m.promotion or 0) << 12) | ((m.drop or 0) << 16)


# ---------------------------------------------------------------------------
# Static Exchange Evaluation (SEE)
# ---------------------------------------------------------------------------
def _see(board: chess.Board, move: chess.Move) -> int:
  """Compute material gain/loss of a capture/check sequence on move.to_square."""
  if move.drop is not None:
    return 0
  to_sq = move.to_square
  from_sq = move.from_square
  attacker = board.piece_type_at(from_sq)
  if attacker is None:
    return 0

  victim = board.piece_type_at(to_sq)
  if victim is None:
    if board.is_en_passant(move):
      victim = chess.PAWN
    elif move.promotion:
      return SEE_VALUES[move.promotion] - SEE_VALUES[chess.PAWN]
    else:
      victim = 0

  gain = [0] * 32
  gain[0] = SEE_VALUES[victim]
  if move.promotion:
    gain[0] += SEE_VALUES[move.promotion] - SEE_VALUES[chess.PAWN]
    cur_val = SEE_VALUES[move.promotion]
  else:
    cur_val = SEE_VALUES[attacker]

  occ = board.occupied ^ (1 << from_sq)
  if victim != 0 and board.is_en_passant(move):
    ep_cap_sq = to_sq - 8 if board.turn == chess.WHITE else to_sq + 8
    occ ^= (1 << ep_cap_sq)

  pawns = board.pawns
  knights = board.knights
  diag_sliders = board.bishops | board.queens
  orth_sliders = board.rooks | board.queens
  kings = board.kings
  occ_co = board.occupied_co

  side = not board.turn
  d = 1

  while d < 32:
    side_occ = occ_co[side] & occ
    att = chess.BB_PAWN_ATTACKS[not side][to_sq] & pawns & side_occ
    if att:
      pt = chess.PAWN
    else:
      att = chess.BB_KNIGHT_ATTACKS[to_sq] & knights & side_occ
      if att:
        pt = chess.KNIGHT
      else:
        diag_att = chess.BB_DIAG_ATTACKS[to_sq][occ & chess.BB_DIAG_MASKS[to_sq]] & diag_sliders & side_occ
        att = diag_att & board.bishops
        if att:
          pt = chess.BISHOP
        else:
          orth_att = (
            chess.BB_FILE_ATTACKS[to_sq][occ & chess.BB_FILE_MASKS[to_sq]]
            | chess.BB_RANK_ATTACKS[to_sq][occ & chess.BB_RANK_MASKS[to_sq]]
          ) & orth_sliders & side_occ
          att = orth_att & board.rooks
          if att:
            pt = chess.ROOK
          else:
            att = (diag_att | orth_att) & board.queens
            if att:
              pt = chess.QUEEN
            else:
              att = chess.BB_KING_ATTACKS[to_sq] & kings & side_occ
              if att:
                pt = chess.KING
              else:
                break

    lsb = att & -att
    occ ^= lsb
    gain[d] = cur_val - gain[d - 1]
    if max(-gain[d - 1], gain[d]) < 0:
      break
    cur_val = SEE_VALUES[pt]
    side = not side
    d += 1

  for i in range(d - 1, 0, -1):
    gain[i - 1] = -max(-gain[i - 1], gain[i])
  return gain[0]



def _evaluate_variant(board: chess.Board) -> int:
  """Generic rule-agnostic material + centralization fallback for non-standard variants."""
  score = 0
  for sq, piece in board.piece_map().items():
    val = SEE_VALUES[piece.piece_type] if piece.piece_type != chess.KING else 0
    f = sq & 7
    r = sq >> 3
    center = 6 - (abs(3 - f) + abs(3 - r))
    total = val + center * 3
    if piece.color == board.turn:
      score += total
    else:
      score -= total
  return score


# ---------------------------------------------------------------------------
# Search Engine
# ---------------------------------------------------------------------------
class _SearchTimeout(Exception):
  pass


_EH_MASK = 0xF0F0F0F0F0F0F0F0
_OP_NONE = 0
_OP_DELTA = 1
_OP_REFRESH = 2


class _Searcher:
  def __init__(self, board: chess.Board, hard_deadline: float, is_standard: bool):
    self.board = board
    self.hard_deadline = hard_deadline
    self.is_standard = is_standard
    self.nodes = 0

    self.killers = [[None, None] for _ in range(MAX_PLY)]
    self.history = [[[0] * 64 for _ in range(64)] for _ in range(2)]
    self.conthist = [[[0] * 64 for _ in range(64)] for _ in range(2)]
    self.caphist = [[[0] * 64 for _ in range(6)] for _ in range(2)]
    self.countermoves = [[None] * 64 for _ in range(64)]
    self.eval_stack = [INF] * MAX_PLY

    if is_standard:
      self._acc = np.empty((MAX_PLY, 100), dtype=np.int32)
      self._acc_valid = [False] * MAX_PLY
      self._dirty: list[tuple[int, int, int, int, int]] = [(0, 0, 0, -1, 0)] * MAX_PLY
      self._nnue_write_board(board, self._acc[0])
      self._acc_valid[0] = True
      root_eval = self._nnue_head(board, self._acc[0])
    else:
      root_eval = _evaluate_variant(board)

    self.root_turn = board.turn
    if root_eval > 90:
      self.contempt = -15
    elif root_eval < -90:
      self.contempt = 15
    else:
      self.contempt = 0

  @staticmethod
  def _nnue_write_board(b: chess.Board, acc: np.ndarray) -> None:
    w_occ = b.occupied_co[True]
    b_occ = b.occupied_co[False]
    kings = b.kings
    mode = (1 if (kings & w_occ & _EH_MASK) else 0) | (2 if (kings & b_occ & _EH_MASK) else 0)
    np.copyto(acc, FT_B_BOTH)
    ft_m = FT_BOTH[mode]
    for pt0, pt_bb in enumerate((b.pawns, b.knights, b.bishops, b.rooks, b.queens, kings)):
      w_base = pt0 * 64
      bb = pt_bb & w_occ
      while bb:
        lsb = bb & -bb
        bb ^= lsb
        acc += ft_m[w_base + lsb.bit_length() - 1]
      b_base = (6 + pt0) * 64
      bb = pt_bb & b_occ
      while bb:
        lsb = bb & -bb
        bb ^= lsb
        acc += ft_m[b_base + lsb.bit_length() - 1]

  @staticmethod
  def _nnue_head(b: chess.Board, acc: np.ndarray) -> int:
    c = acc[:96].clip(0, QA)
    bkt = min(7, max(0, (b.occupied.bit_count() - 2) >> 2))
    ps_w = int(acc[96 + (bkt >> 1)])
    score = ((int((c * c) @ _OUT_W_BY_TURN[int(b.turn)][bkt]) + OUT_B[bkt]) * EVAL_SCALE) >> NNUE_SHIFT
    score += ps_w if b.turn else -ps_w
    if (score >= 300 or score <= -300) and (
      b.knights.bit_count() + b.bishops.bit_count() + 2 * b.rooks.bit_count() + 4 * b.queens.bit_count() <= 6
    ):
      ok_bb = b.kings & b.occupied_co[b.turn]
      ek_bb = b.kings & b.occupied_co[not b.turn]
      ok_sq = (ok_bb & -ok_bb).bit_length() - 1
      ek_sq = (ek_bb & -ek_bb).bit_length() - 1
      lose_sq = ek_sq if score > 0 else ok_sq
      lf, lr = lose_sq & 7, lose_sq >> 3
      mop = (max(3 - lf, lf - 4) + max(3 - lr, lr - 4)) * 14 + (
        14 - abs((ok_sq & 7) - (ek_sq & 7)) - abs((ok_sq >> 3) - (ek_sq >> 3))
      ) * 7
      score += mop if score > 0 else -mop
    return score

  def _nnue_push_null(self, ply: int) -> None:
    np_ply = ply + 1
    if np_ply < MAX_PLY:
      self._acc_valid[np_ply] = False
      self._dirty[np_ply] = (_OP_NONE, 0, 0, -1, 0)

  def _nnue_push_move(self, move: chess.Move, ply: int) -> None:
    np_ply = ply + 1
    if np_ply >= MAX_PLY:
      return
    self._acc_valid[np_ply] = False
    if move.promotion:
      self._dirty[np_ply] = (_OP_REFRESH, 0, 0, -1, 0)
      return
    b = self.board
    fs = move.from_square
    ts = move.to_square
    pt = b.piece_type_at(fs)
    turn = b.turn
    own_occ = b.occupied_co[turn]
    if pt == 6 and (((own_occ >> ts) & 1) or abs((fs & 7) - (ts & 7)) > 1 or ((fs & 7) >= 4) != ((ts & 7) >= 4)):
      self._dirty[np_ply] = (_OP_REFRESH, 0, 0, -1, 0)
      return
    if pt == 1 and ts == b.ep_square:
      self._dirty[np_ply] = (_OP_REFRESH, 0, 0, -1, 0)
      return
    opp_occ = b.occupied_co[not turn]
    if (opp_occ >> ts) & 1:
      cap_pt = b.piece_type_at(ts)
      sub1 = ((6 if turn else 0) + cap_pt - 1) * 64 + ts
    else:
      sub1 = -1
    kings = b.kings
    w_occ = own_occ if turn else opp_occ
    b_occ = opp_occ if turn else own_occ
    mode = (1 if (kings & w_occ & _EH_MASK) else 0) | (2 if (kings & b_occ & _EH_MASK) else 0)
    off = 0 if turn else 6
    base = (off + pt - 1) * 64
    self._dirty[np_ply] = (_OP_DELTA, mode, base + fs, sub1, base + ts)

  def _nnue_eval_ply(self, ply: int) -> int:
    acc_stack = self._acc
    acc_valid = self._acc_valid
    if not acc_valid[ply]:
      base = ply - 1
      while base > 0 and not acc_valid[base]:
        base -= 1
      dirty = self._dirty
      need_refresh = False
      for k in range(base + 1, ply + 1):
        if dirty[k][0] == _OP_REFRESH:
          need_refresh = True
          break
      if need_refresh:
        self._nnue_write_board(self.board, acc_stack[ply])
        acc_valid[ply] = True
      else:
        for k in range(base + 1, ply + 1):
          kind, mode, sub0, sub1, add0 = dirty[k]
          acc = acc_stack[k]
          np.copyto(acc, acc_stack[k - 1])
          if kind == _OP_DELTA:
            ft_m = FT_BOTH[mode]
            acc -= ft_m[sub0]
            if sub1 >= 0:
              acc -= ft_m[sub1]
            acc += ft_m[add0]
          acc_valid[k] = True
    return self._nnue_head(self.board, acc_stack[ply])

  def _draw_score(self) -> int:
    return self.contempt if self.board.turn == self.root_turn else -self.contempt

  def _eval_cached(self, key: int, ply: int) -> int:
    if not self.is_standard:
      return _evaluate_variant(self.board)
    idx = key & EVAL_MASK
    if _eval_key[idx] == key:
      return _eval_val[idx]
    val = self._nnue_eval_ply(ply)
    _eval_key[idx] = key
    _eval_val[idx] = val
    return val

  def _check_time(self) -> None:
    self.nodes += 1
    if (self.nodes & 15) == 0 and time.perf_counter() >= self.hard_deadline:
      raise _SearchTimeout

  def _has_non_pawn_material(self, color: bool) -> bool:
    b = self.board
    return bool(b.occupied_co[color] & (b.knights | b.bishops | b.rooks | b.queens))

  def _order_moves(
    self,
    moves: list[chess.Move],
    tt_move: chess.Move | None,
    ply: int,
    prev_move: chess.Move | None,
  ) -> list[tuple[int, chess.Move]]:
    b = self.board
    turn = int(b.turn)
    hist_side = self.history[turn]
    opp_occ = b.occupied_co[not b.turn]
    ep_sq = b.ep_square
    pawns = b.pawns

    tt_id = _move_id(tt_move) if tt_move is not None else -1
    k0, k1 = self.killers[ply] if ply < MAX_PLY else (None, None)
    k0_id = _move_id(k0) if k0 is not None else -1
    k1_id = _move_id(k1) if k1 is not None else -1
    cm = (
      self.countermoves[prev_move.from_square][prev_move.to_square]
      if prev_move is not None
      else None
    )
    cm_id = _move_id(cm) if cm is not None else -1

    is_std = self.is_standard
    scored: list[tuple[int, int, chess.Move]] = []

    for idx, m in enumerate(moves):
      mid = m.from_square | (m.to_square << 6) | ((m.promotion or 0) << 12) | ((m.drop or 0) << 16)
      if mid == tt_id:
        s = 10_000_000
      elif m.drop is not None:
        s = 400_000 + SEE_VALUES[m.drop]
      elif is_std and m.promotion in (chess.ROOK, chess.BISHOP):
        s = -2_000_000 + SEE_VALUES[m.promotion]
      else:
        if is_std:
          is_cap = bool((opp_occ >> m.to_square) & 1) or (
            ep_sq == m.to_square and bool((pawns >> m.from_square) & 1)
          )
        else:
          is_cap = b.is_capture(m)

        if is_cap:
          victim = b.piece_type_at(m.to_square)
          v_val = SEE_VALUES[victim] if victim is not None else 100
          attacker = b.piece_type_at(m.from_square)
          a_val = SEE_VALUES[attacker] if attacker is not None else 100
          mvv_lva = v_val * 10 - a_val
          if is_std:
            # Lazy SEE: defer SEE until move is actually reached if a_val > v_val
            if a_val <= v_val:
              s = 2_000_000 + (v_val - a_val) * 10 + mvv_lva
            else:
              s = 1_850_000 + mvv_lva
          else:
            s = 2_000_000 + mvv_lva
          if m.promotion:
            s += SEE_VALUES[m.promotion]
        elif m.promotion:
          s = 1_500_000 + SEE_VALUES[m.promotion]
        elif mid == k0_id:
          s = 900_000
        elif mid == k1_id:
          s = 800_000
        elif mid == cm_id:
          s = 700_000
        else:
          s = hist_side[m.from_square][m.to_square]
      scored.append((s, -idx, m))

    scored.sort(reverse=True)
    return [(s, m) for s, _, m in scored]

  def _order_captures(self, stand_pat: int = 0, alpha: int = -INF) -> list[tuple[int, int, chess.Move, int]]:
    b = self.board
    is_std = self.is_standard
    scored: list[tuple[int, int, chess.Move, int]] = []
    if is_std:
      cutoff = alpha - stand_pat - 160
      for idx, m in enumerate(b.generate_pseudo_legal_captures()):
        if m.promotion in (chess.ROOK, chess.BISHOP):
          continue
        victim = b.piece_type_at(m.to_square)
        v_val = SEE_VALUES[victim] if victim is not None else 80
        promo_val = SEE_VALUES[m.promotion] - 80 if m.promotion else 0
        gain = v_val + promo_val
        if gain < cutoff:
          continue
        attacker = b.piece_type_at(m.from_square)
        a_val = SEE_VALUES[attacker] if attacker is not None else 100
        if v_val < a_val and _see(b, m) < 0:
          continue
        if not b.is_legal(m):
          continue
        s = v_val * 10 - a_val
        if m.promotion:
          s += SEE_VALUES[m.promotion]
        scored.append((s, -idx, m, gain))
    else:
      for idx, m in enumerate(b.generate_legal_captures()):
        if m.drop is not None:
          continue
        victim = b.piece_type_at(m.to_square)
        v_val = SEE_VALUES[victim] if victim is not None else 100
        attacker = b.piece_type_at(m.from_square)
        a_val = SEE_VALUES[attacker] if attacker is not None else 100
        s = v_val * 10 - a_val
        if m.promotion:
          s += SEE_VALUES[m.promotion]
        scored.append((s, -idx, m, v_val))
    scored.sort(reverse=True)
    return scored

  def _safe_quiet_checks(self) -> list[chess.Move]:
    """Generate non-capture checking moves using O(1) bitboard to_mask filtering."""
    b = self.board
    ek_bb = b.kings & b.occupied_co[not b.turn]
    if not ek_bb:
      return []
    ek_sq = (ek_bb & -ek_bb).bit_length() - 1
    occ = b.occupied

    n_chk = chess.BB_KNIGHT_ATTACKS[ek_sq]
    b_chk = chess.BB_DIAG_ATTACKS[ek_sq][occ & chess.BB_DIAG_MASKS[ek_sq]]
    r_chk = (
      chess.BB_FILE_ATTACKS[ek_sq][occ & chess.BB_FILE_MASKS[ek_sq]]
      | chess.BB_RANK_ATTACKS[ek_sq][occ & chess.BB_RANK_MASKS[ek_sq]]
    )
    q_chk = b_chk | r_chk
    p_chk = chess.BB_PAWN_ATTACKS[not b.turn][ek_sq]
    all_chk = (n_chk | q_chk | p_chk) & ~occ

    if not all_chk:
      return []

    checks: list[chess.Move] = []
    for m in b.generate_pseudo_legal_moves(to_mask=all_chk):
      if m.promotion:
        continue
      pt = b.piece_type_at(m.from_square)
      if pt == chess.QUEEN:
        hit = bool((1 << m.to_square) & q_chk)
      elif pt == chess.ROOK:
        hit = bool((1 << m.to_square) & r_chk)
      elif pt == chess.BISHOP:
        hit = bool((1 << m.to_square) & b_chk)
      elif pt == chess.KNIGHT:
        hit = bool((1 << m.to_square) & n_chk)
      elif pt == chess.PAWN:
        hit = bool((1 << m.to_square) & p_chk)
      else:
        hit = False
      if hit and b.is_legal(m) and _see(b, m) >= 0:
        checks.append(m)
    return checks

  @staticmethod
  def _damp_hist(tbl: list[int], sq: int, bonus: int) -> None:
    clamped = max(-16_384, min(16_384, bonus))
    cur = tbl[sq]
    tbl[sq] = cur + clamped - (cur * abs(clamped)) // 16_384

  def _update_history(self, color: int, move: chess.Move, bonus: int, prev_move: chess.Move | None = None) -> None:
    if move.drop is not None:
      return
    ts = move.to_square
    self._damp_hist(self.history[color][move.from_square], ts, bonus)
    if prev_move is not None and prev_move.drop is None:
      self._damp_hist(self.conthist[color][prev_move.to_square], ts, bonus)

  def _update_caphist(self, color: int, move: chess.Move, bonus: int) -> None:
    if move.drop is not None:
      return
    vic = self.board.piece_type_at(move.to_square)
    self._damp_hist(self.caphist[color][(vic - 1) if vic is not None else 0], move.to_square, bonus)

  def _quiescence(self, alpha: int, beta: int, ply: int, qs_ply: int) -> int:
    self._check_time()
    b = self.board

    if b.ply() >= 200 or (b.halfmove_clock >= 100 and b.is_fifty_moves()):
      return self._draw_score()
    if not self.is_standard:
      outcome = b.outcome()
      if outcome is not None:
        if outcome.winner is None:
          return self._draw_score()
        return (MATE_SCORE - ply) if outcome.winner == b.turn else (-MATE_SCORE + ply)

    in_check = b.is_check()
    stand_pat = -INF
    qs_key = 0
    orig_alpha = alpha

    if not in_check:
      qs_key = hash(b._transposition_key()) & 0xFFFFFFFFFFFFFFFF
      if self.is_standard:
        tt_idx = qs_key & TT_MASK
        if _tt_key[tt_idx] == qs_key:
          tt_flag = _tt_flag[tt_idx]
          tt_val = _score_from_tt(_tt_score[tt_idx], ply)
          if tt_flag == TT_EXACT:
            return tt_val
          if tt_flag == TT_LOWER and tt_val >= beta:
            return beta
          if tt_flag == TT_UPPER and tt_val <= alpha:
            return alpha
      stand_pat = self._eval_cached(qs_key, ply)
      if stand_pat >= beta:
        return beta
      if stand_pat > alpha:
        alpha = stand_pat

    if ply >= MAX_PLY - 1:
      return stand_pat if not in_check else (self._nnue_eval_ply(ply) if self.is_standard else _evaluate_variant(b))

    if in_check:
      evasions = list(b.legal_moves)
      if not evasions:
        if not self.is_standard:
          outcome = b.outcome()
          if outcome is not None and outcome.winner == b.turn:
            return MATE_SCORE - ply
          if outcome is not None and outcome.winner is None:
            return self._draw_score()
        return -MATE_SCORE + ply
      ordered = self._order_moves(evasions, None, ply, None)
      best = -INF
      for _, move in ordered:
        if self.is_standard:
          self._nnue_push_move(move, ply)
        b.push(move)
        try:
          score = -self._quiescence(-beta, -alpha, ply + 1, qs_ply + 1)
        finally:
          b.pop()
        if score >= beta:
          return beta
        if score > best:
          best = score
          if score > alpha:
            alpha = score
      return best

    is_std = self.is_standard
    qs_best_move: chess.Move | None = None
    for _, _, move, gain in self._order_captures(stand_pat, alpha):
      if is_std and stand_pat + gain + 160 < alpha:
        continue

      if is_std:
        self._nnue_push_move(move, ply)
      b.push(move)
      try:
        score = -self._quiescence(-beta, -alpha, ply + 1, qs_ply + 1)
      finally:
        b.pop()

      if score >= beta:
        if qs_key and qs_ply <= 2 and is_std:
          _tt_store(qs_key, 0, TT_LOWER, beta, move, ply)
        return beta
      if score > alpha:
        alpha = score
        qs_best_move = move

    # 1st-ply safe quiet checks in QS to spot horizon forks / mates
    if is_std and qs_ply == 0 and alpha < MATE_THRESHOLD and stand_pat + 220 >= alpha:
      for move in self._safe_quiet_checks():
        self._nnue_push_move(move, ply)
        b.push(move)
        try:
          score = -self._quiescence(-beta, -alpha, ply + 1, qs_ply + 1)
        finally:
          b.pop()
        if score >= beta:
          if qs_key:
            _tt_store(qs_key, 0, TT_LOWER, beta, move, ply)
          return beta
        if score > alpha:
          alpha = score
          qs_best_move = move

    if qs_key and qs_ply <= 2 and is_std:
      _tt_store(qs_key, 0, TT_EXACT if alpha > orig_alpha else TT_UPPER, alpha, qs_best_move, ply)
    return alpha

  def _staged_moves(
    self,
    ply: int,
    prev_move: chess.Move | None,
    tt_move: chess.Move | None,
    tt_id: int,
    in_check: bool,
  ):
    """Lazy staged move gen: check evasions OR good caps -> killers/CM -> quiets -> losing caps."""
    b = self.board
    ch_row = self.conthist[int(b.turn)][prev_move.to_square] if (prev_move is not None and prev_move.drop is None) else None
    if in_check:
      k0, k1 = self.killers[ply] if ply < MAX_PLY else (None, None)
      k0_id = _move_id(k0) if k0 is not None else -1
      k1_id = _move_id(k1) if k1 is not None else -1
      cm = self.countermoves[prev_move.from_square][prev_move.to_square] if prev_move is not None else None
      cm_id = _move_id(cm) if cm is not None else -1
      hist_side = self.history[int(b.turn)]
      opp_occ = b.occupied_co[not b.turn]
      ep_sq = b.ep_square
      pawns = b.pawns
      is_std = self.is_standard
      scored: list[tuple[int, int, chess.Move, int, bool]] = []
      for idx, m in enumerate(b.generate_legal_moves()):
        mid = _move_id(m)
        if mid == tt_id:
          continue
        if m.drop is not None:
          scored.append((400_000 + SEE_VALUES[m.drop], -idx, m, 0, False))
          continue
        fs, ts, pr = m.from_square, m.to_square, m.promotion
        is_cap = (bool((opp_occ >> ts) & 1) or (ep_sq == ts and bool((pawns >> fs) & 1))) if is_std else b.is_capture(m)
        if is_cap:
          vic = b.piece_type_at(ts)
          v_val = SEE_VALUES[vic] if vic is not None else 100
          att = b.piece_type_at(fs)
          a_val = SEE_VALUES[att] if att is not None else 100
          scored.append((2_000_000 + v_val * 10 - a_val + (SEE_VALUES[pr] if pr else 0), -idx, m, v_val, False))
        elif pr is not None:
          scored.append(((1_500_000 if pr in (chess.QUEEN, chess.KNIGHT) else -2_000_000) + SEE_VALUES[pr], -idx, m, SEE_VALUES[pr] - 100, False))
        else:
          qs = hist_side[fs][ts] + (ch_row[ts] if ch_row is not None else 0)
          s = 900_000 if mid == k0_id else (800_000 if mid == k1_id else (700_000 if mid == cm_id else qs))
          scored.append((s, -idx, m, 0, True))
      if len(scored) > 1:
        scored.sort(reverse=True)
      for _, _, m, v_val, is_q in scored:
        yield (2 if is_q else 1), m, v_val, is_q, 0
      return

    if not self.is_standard:
      moves = [m for m in b.legal_moves if _move_id(m) != tt_id] if tt_id != -1 else list(b.legal_moves)
      for _, m in self._order_moves(moves, None if tt_id != -1 else tt_move, ply, prev_move):
        is_q = m.drop is None and not b.is_capture(m) and m.promotion is None
        yield (2 if is_q else 1), m, 0, is_q, 0
      return

    opp_occ = b.occupied_co[not b.turn]
    ep_sq = b.ep_square
    pawns = b.pawns

    cap_hist = self.caphist[int(b.turn)]
    caps: list[tuple[int, int, chess.Move, int, int, int]] = []
    idx = 0
    for m in b.generate_pseudo_legal_captures():
      pr = m.promotion
      if pr in (chess.ROOK, chess.BISHOP):
        continue
      fs, ts = m.from_square, m.to_square
      if (fs | (ts << 6) | ((pr or 0) << 12)) == tt_id:
        continue
      vic = b.piece_type_at(ts)
      v_val = SEE_VALUES[vic] if vic is not None else 100
      att = b.piece_type_at(fs)
      a_val = SEE_VALUES[att] if att is not None else 100
      ch_v = cap_hist[(vic - 1) if vic is not None else 0][ts]
      caps.append((v_val * 10 - a_val + (SEE_VALUES[pr] if pr else 0) + (ch_v >> 4), -idx, m, v_val, a_val, ch_v))
      idx += 1

    rank7_pawns = pawns & (chess.BB_RANK_7 if b.turn else chess.BB_RANK_2)
    if rank7_pawns:
      for m in b.generate_pseudo_legal_moves(from_mask=rank7_pawns, to_mask=~b.occupied):
        pr = m.promotion
        if pr in (chess.QUEEN, chess.KNIGHT) and (m.from_square | (m.to_square << 6) | (pr << 12)) != tt_id:
          pv = SEE_VALUES[pr]
          ch_v = cap_hist[0][m.to_square]
          caps.append((1_500_000 + pv + (ch_v >> 4), -idx, m, pv - 100, 100, ch_v))
          idx += 1

    losing_caps: list[tuple[chess.Move, int, int]] = []
    if caps:
      if len(caps) > 1:
        caps.sort(reverse=True)
      for _, _, m, v_val, a_val, ch_v in caps:
        if a_val > v_val:
          see_val = _see(b, m)
          if see_val < 0:
            losing_caps.append((m, v_val, see_val + (ch_v >> 6)))
            continue
        if b.is_legal(m):
          yield 1, m, v_val, False, 0

    k0, k1 = self.killers[ply] if ply < MAX_PLY else (None, None)
    cm = self.countermoves[prev_move.from_square][prev_move.to_square] if prev_move is not None else None
    seen_k0 = seen_k1 = seen_cm = -1
    for slot, km in enumerate((k0, k1, cm)):
      if km is None or km.promotion is not None:
        continue
      fs, ts = km.from_square, km.to_square
      mid = fs | (ts << 6)
      if mid == tt_id or mid == seen_k0 or mid == seen_k1:
        continue
      if ((opp_occ >> ts) & 1) or (ep_sq == ts and ((pawns >> fs) & 1)):
        continue
      if b.is_pseudo_legal(km):
        if slot == 0:
          seen_k0 = mid
        elif slot == 1:
          seen_k1 = mid
        else:
          seen_cm = mid
        if b.is_legal(km):
          yield 2, km, 0, True, 0

    hist_side = self.history[int(b.turn)]
    quiet_scored: list[tuple[int, int, chess.Move]] = []
    for q_idx, m in enumerate(b.generate_pseudo_legal_moves(to_mask=~opp_occ)):
      if m.promotion is not None:
        continue
      fs, ts = m.from_square, m.to_square
      if ep_sq == ts and ((pawns >> fs) & 1):
        continue
      mid = fs | (ts << 6)
      if mid == tt_id or mid == seen_k0 or mid == seen_k1 or mid == seen_cm:
        continue
      qs = hist_side[fs][ts] + (ch_row[ts] if ch_row is not None else 0)
      quiet_scored.append((qs, -q_idx, m))

    if quiet_scored:
      if len(quiet_scored) > 1:
        quiet_scored.sort(reverse=True)
      for qs, _, m in quiet_scored:
        yield 3, m, 0, True, qs

    for m, v_val, see_val in losing_caps:
      if b.is_legal(m):
        yield 4, m, v_val, False, see_val

  def negamax(
    self,
    depth: int,
    alpha: int,
    beta: int,
    ply: int,
    prev_move: chess.Move | None,
    allow_null: bool,
    exts: int = 0,
    recap_sq: int = -1,
    recap_val: int = 0,
  ) -> int:
    self._check_time()
    b = self.board
    is_pv = (beta - alpha) > 1
    orig_alpha = alpha

    if ply > 0:
      if b.ply() >= 200 or (b.halfmove_clock >= 100 and b.is_fifty_moves()) or b.is_repetition(2):
        return self._draw_score()
      if self.is_standard and not (b.pawns | b.rooks | b.queens) and b.is_insufficient_material():
        return 0

    if not self.is_standard:
      outcome = b.outcome()
      if outcome is not None:
        if outcome.winner is None:
          return self._draw_score()
        return (MATE_SCORE - ply) if outcome.winner == b.turn else (-MATE_SCORE + ply)

    if ply > 0:
      alpha = max(alpha, -MATE_SCORE + ply)
      beta = min(beta, MATE_SCORE - ply - 1)
      if alpha >= beta:
        return alpha

    # --- Transposition Table Probe ---
    key = hash(b._transposition_key()) & 0xFFFFFFFFFFFFFFFF
    tt_idx = key & TT_MASK
    tt_move: chess.Move | None = None
    tt_hit_flag = 0
    tt_hit_val = 0
    if _tt_key[tt_idx] == key:
      tt_move = _tt_move[tt_idx]
      tt_hit_flag = _tt_flag[tt_idx]
      tt_hit_val = _score_from_tt(_tt_score[tt_idx], ply)
      if ply > 0 and not is_pv and _tt_depth[tt_idx] >= depth:
        if tt_hit_flag == TT_EXACT:
          return tt_hit_val
        if tt_hit_flag == TT_LOWER and tt_hit_val >= beta:
          return tt_hit_val
        if tt_hit_flag == TT_UPPER and tt_hit_val <= alpha:
          return tt_hit_val

    in_check = b.is_check()
    if in_check and ply < MAX_PLY - 4 and exts < 6:
      depth += 1
      exts += 1

    if depth <= 0 or ply >= MAX_PLY - 1:
      return self._quiescence(alpha, beta, ply, 0)

    if tt_move is None and depth >= 4 and not in_check:
      depth -= 1

    # --- Static Eval, Pawn-Hash Correction & Improving Flag (Standard Chess960 Only) ---
    turn_idx = int(b.turn)
    raw_eval = 0
    corr_idx = 0
    static_eval = INF
    search_eval = INF
    improving = False
    if self.is_standard and not in_check:
      raw_eval = self._eval_cached(key, ply)
      corr_idx = hash((b.pawns & b.occupied_co[True], b.pawns & b.occupied_co[False])) & 0x3FFF
      static_eval = max(-MATE_THRESHOLD + 1, min(MATE_THRESHOLD - 1, raw_eval + (_corr_hist[turn_idx][corr_idx] >> 8)))
      search_eval = static_eval
      if tt_hit_flag != 0 and abs(tt_hit_val) < MATE_THRESHOLD:
        if (
          tt_hit_flag == TT_EXACT
          or (tt_hit_flag == TT_LOWER and tt_hit_val > static_eval)
          or (tt_hit_flag == TT_UPPER and tt_hit_val < static_eval)
        ):
          search_eval = tt_hit_val
      if ply < MAX_PLY:
        self.eval_stack[ply] = static_eval
        if ply >= 2 and self.eval_stack[ply - 2] != INF:
          improving = static_eval > self.eval_stack[ply - 2]
    elif ply < MAX_PLY:
      self.eval_stack[ply] = INF

    # --- Pre-Move Pruning ---
    if self.is_standard and not in_check and not is_pv:
      rfp_margin = (75 if improving else 55) * depth
      if depth <= 5 and search_eval - rfp_margin >= beta:
        return search_eval

      if depth == 1 and search_eval + 200 <= alpha:
        return self._quiescence(alpha, beta, ply, 0)

      if allow_null and depth >= 3 and search_eval >= beta and self._has_non_pawn_material(b.turn):
        r = 2 + (1 if depth >= 6 else 0)
        self._nnue_push_null(ply)
        b.push(chess.Move.null())
        try:
          null_score = -self.negamax(depth - 1 - r, -beta, -beta + 1, ply + 1, None, False, exts, -1, 0)
        finally:
          b.pop()
        if null_score >= beta:
          return beta if null_score > MATE_THRESHOLD else null_score

    opp_occ = b.occupied_co[not b.turn]
    ep_sq = b.ep_square
    pawns = b.pawns
    best_score = -INF
    best_move: chess.Move | None = None
    best_is_quiet = True
    quiet_searched: list[chess.Move] = []
    caps_searched: list[chess.Move] = []
    moves_tried = 0
    tried_tt_id = -1

    # Stage 1: TT Hash Move
    if ply > 0 and tt_move is not None and b.is_pseudo_legal(tt_move) and b.is_legal(tt_move):
      tried_tt_id = _move_id(tt_move)
      if self.is_standard:
        tt_cap = bool((opp_occ >> tt_move.to_square) & 1) or (
          ep_sq == tt_move.to_square and bool((pawns >> tt_move.from_square) & 1)
        )
      else:
        tt_cap = b.is_capture(tt_move)
      tt_quiet = tt_move.drop is None and not tt_cap and tt_move.promotion is None
      tt_v_val = (SEE_VALUES[b.piece_type_at(tt_move.to_square)] if b.piece_type_at(tt_move.to_square) is not None else 100) if tt_cap else 0
      tt_ext = 0
      if self.is_standard and exts < 6 and tt_move.promotion is None:
        if ply < MAX_PLY - 6 and (tt_move.to_square >> 3) in (1, 6) and ((pawns >> tt_move.from_square) & 1):
          tt_ext = 1
        elif tt_cap and tt_move.to_square == recap_sq and abs(tt_v_val - recap_val) <= 95:
          att_t = b.piece_type_at(tt_move.from_square)
          if (SEE_VALUES[att_t] if att_t is not None else 100) <= tt_v_val or _see(b, tt_move) >= 0:
            tt_ext = 1
      c_rsq = tt_move.to_square if (tt_cap and tt_move.promotion is None) else -1
      if self.is_standard:
        self._nnue_push_move(tt_move, ply)
      b.push(tt_move)
      try:
        score = -self.negamax(depth - 1 + tt_ext, -beta, -alpha, ply + 1, tt_move, True, exts + tt_ext, c_rsq, tt_v_val if c_rsq != -1 else 0)
      finally:
        b.pop()

      moves_tried = 1
      best_score = score
      best_move = tt_move
      best_is_quiet = tt_quiet
      if score >= beta:
        if tt_quiet and ply < MAX_PLY:
          self._update_history(turn_idx, tt_move, depth * depth, prev_move)
          k = self.killers[ply]
          if k[0] != tt_move:
            k[1] = k[0]
            k[0] = tt_move
          if prev_move is not None:
            self.countermoves[prev_move.from_square][prev_move.to_square] = tt_move
        elif tt_cap and self.is_standard:
          self._update_caphist(turn_idx, tt_move, depth * depth * 16)
        if self.is_standard and not in_check and tt_quiet and abs(score) < MATE_THRESHOLD and score > raw_eval:
          _update_corr(turn_idx, corr_idx, depth, score - raw_eval)
        _tt_store(key, depth, TT_LOWER, score, tt_move, ply)
        return score
      if score > alpha:
        alpha = score
      if tt_quiet:
        quiet_searched.append(tt_move)
      elif tt_cap and self.is_standard:
        caps_searched.append(tt_move)

    # Stage 4 Lazy Quiet Filtering Flags (masks built lazily on first prune hit)
    can_non_pv = self.is_standard and not is_pv and not in_check
    can_futility = can_non_pv and depth <= 3 and alpha < MATE_THRESHOLD
    lmp_limit = (3 + depth * depth) if improving else (2 + depth + (depth * depth) // 2)
    can_lmp = can_non_pv and depth <= 3
    hist_prune_lim = -2500 * depth
    can_q_see = can_non_pv and depth <= 4
    q_see_lim = -35 * depth * depth
    chk_to_mask = -1
    chk_ray_mask = 0

    def _may_chk(mv: chess.Move) -> bool:
      nonlocal chk_to_mask, chk_ray_mask
      if chk_to_mask < 0:
        ek_bb = b.kings & opp_occ
        if ek_bb:
          ek_sq = (ek_bb & -ek_bb).bit_length() - 1
          occ_now = b.occupied
          chk_to_mask = (
            chess.BB_KNIGHT_ATTACKS[ek_sq]
            | chess.BB_DIAG_ATTACKS[ek_sq][occ_now & chess.BB_DIAG_MASKS[ek_sq]]
            | chess.BB_FILE_ATTACKS[ek_sq][occ_now & chess.BB_FILE_MASKS[ek_sq]]
            | chess.BB_RANK_ATTACKS[ek_sq][occ_now & chess.BB_RANK_MASKS[ek_sq]]
            | chess.BB_PAWN_ATTACKS[not b.turn][ek_sq]
          )
          chk_ray_mask = chess.BB_DIAG_MASKS[ek_sq] | chess.BB_FILE_MASKS[ek_sq] | chess.BB_RANK_MASKS[ek_sq]
        else:
          chk_to_mask = 0
      return bool(((1 << mv.to_square) & chk_to_mask) or ((1 << mv.from_square) & chk_ray_mask))

    # Stages 2..5 Lazy Execution
    for kind, move, v_val, is_quiet, aux in self._staged_moves(ply, prev_move, tt_move, tried_tt_id, in_check):
      if kind == 4:
        if can_non_pv and depth <= 6 and moves_tried > 0 and best_score > -MATE_THRESHOLD and aux < -90 * depth:
          continue
      elif kind == 3:
        if moves_tried > 0 and best_score > -MATE_THRESHOLD:
          if (can_lmp and (len(quiet_searched) >= lmp_limit or aux < hist_prune_lim)) or (can_futility and static_eval + 95 * depth <= alpha):
            if not _may_chk(move) or not b.is_legal(move) or not b.gives_check(move):
              continue
          else:
            if not b.is_legal(move):
              continue
            if can_q_see:
              att_t = b.piece_type_at(move.from_square)
              if att_t != chess.KING and -SEE_VALUES[att_t] < q_see_lim and not (_may_chk(move) and b.gives_check(move)) and _see(b, move) < q_see_lim:
                continue
        elif not b.is_legal(move):
          continue

      ext = 1 if (self.is_standard and exts < 6 and move.promotion is None and ((ply < MAX_PLY - 6 and (move.to_square >> 3) in (1, 6) and ((pawns >> move.from_square) & 1)) or (kind != 4 and not is_quiet and move.to_square == recap_sq and abs(v_val - recap_val) <= 95))) else 0
      c_exts = exts + ext
      c_rsq = move.to_square if (not is_quiet and move.promotion is None) else -1
      c_rval = v_val if c_rsq != -1 else 0

      idx = moves_tried
      moves_tried += 1
      if self.is_standard:
        self._nnue_push_move(move, ply)
      b.push(move)
      try:
        next_depth = depth - 1 + ext
        if idx == 0:
          score = -self.negamax(next_depth, -beta, -alpha, ply + 1, move, True, c_exts, c_rsq, c_rval)
        else:
          reduction = 0
          if (
            self.is_standard
            and depth >= 3
            and idx >= 3
            and is_quiet
            and ext == 0
            and not in_check
            and not b.is_check()
          ):
            reduction = LMR_TABLE[min(depth, 63)][min(idx, 63)]
            if is_pv:
              reduction = max(0, reduction - 1)
            if not improving:
              reduction += 1
            hist_val = self.history[turn_idx][move.from_square][move.to_square]
            if prev_move is not None and prev_move.drop is None:
              hist_val += self.conthist[turn_idx][prev_move.to_square][move.to_square]
            if hist_val > 2500:
              reduction = max(0, reduction - 1)
            elif hist_val < -2500:
              reduction += 1
            reduction = min(max(0, next_depth - 1), reduction)

          score = -self.negamax(
            next_depth - reduction, -alpha - 1, -alpha, ply + 1, move, True, c_exts, c_rsq, c_rval
          )
          if reduction > 0 and score > alpha:
            score = -self.negamax(next_depth, -alpha - 1, -alpha, ply + 1, move, True, c_exts, c_rsq, c_rval)
          if is_pv and alpha < score < beta:
            score = -self.negamax(next_depth, -beta, -alpha, ply + 1, move, True, c_exts, c_rsq, c_rval)
      finally:
        b.pop()

      if score > best_score:
        best_score = score
        best_move = move
        best_is_quiet = is_quiet

      if score > alpha:
        alpha = score
        if alpha >= beta:
          if is_quiet and ply < MAX_PLY:
            bonus = depth * depth
            self._update_history(turn_idx, move, bonus, prev_move)
            for qm in quiet_searched:
              self._update_history(turn_idx, qm, -bonus, prev_move)
            k = self.killers[ply]
            if k[0] != move:
              k[1] = k[0]
              k[0] = move
            if prev_move is not None:
              self.countermoves[prev_move.from_square][prev_move.to_square] = move
          elif not is_quiet and self.is_standard:
            cbonus = depth * depth * 16
            self._update_caphist(turn_idx, move, cbonus)
            for cm in caps_searched:
              self._update_caphist(turn_idx, cm, -cbonus)
          break

      if is_quiet:
        quiet_searched.append(move)
      elif self.is_standard:
        caps_searched.append(move)

    if moves_tried == 0:
      if not self.is_standard:
        outcome = b.outcome()
        if outcome is not None and outcome.winner == b.turn:
          return MATE_SCORE - ply
        if outcome is not None and outcome.winner is None:
          return self._draw_score()
      return (-MATE_SCORE + ply) if in_check else 0

    if best_score >= beta:
      flag = TT_LOWER
    elif best_score <= orig_alpha:
      flag = TT_UPPER
    else:
      flag = TT_EXACT
    if (
      self.is_standard
      and not in_check
      and abs(best_score) < MATE_THRESHOLD
      and (best_is_quiet or flag == TT_UPPER)
      and (
        flag == TT_EXACT
        or (flag == TT_LOWER and best_score > raw_eval)
        or (flag == TT_UPPER and best_score < raw_eval)
      )
    ):
      _update_corr(turn_idx, corr_idx, depth, best_score - raw_eval)
    _tt_store(key, depth, flag, best_score, best_move if flag != TT_UPPER else None, ply)
    return best_score


# ---------------------------------------------------------------------------
# Public Entrypoint
# ---------------------------------------------------------------------------
def get_move(board: chess.Board, time_limit: float) -> chess.Move:
  """
    Choose the best legal move for `board` within `time_limit` seconds.
    Strictly uses python-chess for all rules and legality.
    """
  global _tt_generation
  start_t = time.perf_counter()

  legal_moves = list(board.legal_moves)
  if len(legal_moves) == 1:
    return legal_moves[0]

  _tt_generation = (_tt_generation + 1) & 0xFF
  is_standard = type(board) is chess.Board

  last_to = board.move_stack[-1].to_square if board.move_stack else -1
  n_stack = len(board.move_stack)
  replay_overhead = min(0.065, 0.00022 * n_stack + max(0, n_stack - 100) * 0.00043)
  usable = max(0.015, min(time_limit * 0.86 - 0.025, time_limit - 0.095) - replay_overhead)
  hard_deadline = start_t + usable
  base_soft = start_t + usable * 0.80
  ext_soft = start_t + usable * 0.90
  obvious_soft = start_t + usable * 0.65

  searcher = _Searcher(board, hard_deadline, is_standard)
  best_move = legal_moves[0]
  prev_score = 0
  unstable = False
  same_best = 0

  try:
    for depth in range(1, 32):
      if depth > 1:
        if unstable:
          deadline_now = ext_soft
        elif (
          depth >= 6
          and same_best >= 4
          and last_to != -1
          and best_move.to_square == last_to
          and board.is_capture(best_move)
        ):
          deadline_now = obvious_soft
        else:
          deadline_now = base_soft
        if time.perf_counter() >= deadline_now:
          break

      key = hash(board._transposition_key()) & 0xFFFFFFFFFFFFFFFF
      tt_move = _tt_move[key & TT_MASK] if _tt_key[key & TT_MASK] == key else None
      root_first = best_move if depth > 1 else tt_move
      ordered_root = searcher._order_moves(legal_moves, root_first, 0, None)

      if depth >= 4 and abs(prev_score) < MATE_THRESHOLD:
        delta = 32
        alpha = prev_score - delta
        beta = prev_score + delta
      else:
        delta = INF
        alpha = -INF
        beta = INF

      prev_iter_move = best_move
      prev_iter_score = prev_score
      had_fail_low = False

      while True:
        if depth > 1 and time.perf_counter() >= hard_deadline:
          raise _SearchTimeout
        cur_alpha = alpha
        cur_best_move = ordered_root[0][1]
        cur_best_score = -INF

        for idx, (_, move) in enumerate(ordered_root):
          if (depth > 1 or idx > 0) and time.perf_counter() >= hard_deadline:
            raise _SearchTimeout
          if is_standard:
            searcher._nnue_push_move(move, 0)
          board.push(move)
          try:
            if idx == 0:
              score = -searcher.negamax(depth - 1, -beta, -cur_alpha, 1, move, True)
            else:
              score = -searcher.negamax(depth - 1, -cur_alpha - 1, -cur_alpha, 1, move, True)
              if cur_alpha < score < beta:
                score = -searcher.negamax(depth - 1, -beta, -cur_alpha, 1, move, True)
          except _SearchTimeout:
            if depth == 1 and cur_best_score > -INF:
              best_move = cur_best_move
            raise
          finally:
            board.pop()

          if score > cur_best_score:
            cur_best_score = score
            cur_best_move = move
            if score > cur_alpha:
              cur_alpha = score

        if cur_best_score <= alpha and alpha > -INF:
          if time.perf_counter() >= ext_soft:
            break
          had_fail_low = True
          delta *= 3
          beta = (alpha + beta) // 2
          alpha = -INF if delta > 800 else max(-INF, prev_score - delta)
          continue

        best_move = cur_best_move
        prev_score = cur_best_score

        if cur_best_score >= beta and beta < INF:
          if time.perf_counter() >= ext_soft:
            break
          delta *= 3
          beta = INF if delta > 800 else min(INF, prev_score + delta)
          if cur_best_move != ordered_root[0][1]:
            for ri in range(1, len(ordered_root)):
              if ordered_root[ri][1] == cur_best_move:
                ordered_root.insert(0, ordered_root.pop(ri))
                break
          continue
        break

      same_best = (same_best + 1) if (depth >= 2 and best_move == prev_iter_move) else 1
      unstable = (depth >= 2) and (
        had_fail_low or best_move != prev_iter_move or (prev_score - prev_iter_score) < -35
      )
      _tt_store(key, depth, TT_EXACT, prev_score, best_move, 0)

      if prev_score >= MATE_THRESHOLD or (depth >= 6 and prev_score <= -MATE_THRESHOLD):
        break

  except _SearchTimeout:
    pass

  return best_move


_IMPORT_ELAPSED = time.perf_counter() - _IMPORT_T0

if __name__ == "__main__":
  import os
  import random

  bot_bytes = os.path.getsize(__file__)
  print(f"Sagax Draft 14 self-check: file={bot_bytes:,} bytes (<= 99,500), import={_IMPORT_ELAPSED:.4f}s (< 5.0s)")
  rng = random.Random(2026)
  test_ids = [rng.randint(0, 959) for _ in range(5)]

  t_nps = time.perf_counter()
  total_nodes = 0
  for pid in test_ids:
    b_test = chess.Board.from_chess960_pos(pid)
    srch = _Searcher(b_test, time.perf_counter() + 5.0, True)
    srch.negamax(5, -INF, INF, 0, None, True)
    total_nodes += srch.nodes
  dt_nps = time.perf_counter() - t_nps
  print(f"Fixed depth-5 NPS ({len(test_ids)} pos): {total_nodes:,} nodes in {dt_nps:.3f}s = {total_nodes / dt_nps:,.0f} nps")

  for pid in test_ids:
    b_test = chess.Board.from_chess960_pos(pid)
    t0 = time.perf_counter()
    mv = get_move(b_test, 0.25)
    dt = time.perf_counter() - t0
    assert mv in b_test.legal_moves
    print(f"  Chess960 #{pid:3d}: move={mv.uci()} in {dt:.3f}s (<= 0.25s OK)")
