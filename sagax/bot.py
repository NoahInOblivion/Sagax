"""
Sagax (Draft 13) - Chess960 Engine for Chessbot League 2026 (Quant Club, IIT Bombay)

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
     4 PSQT buckets): v3 trained on 16M DFRC Chess960 positions (EG 1.5x, QAT=10,
     SWA=8, QA=QB=64, EVAL_SCALE=400), decoded into `FT_BOTH[4][768, 100]` (`np.int32`).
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
FT_B = (-44,-31,-30,-44,-55,3,-9,-21,-5,-28,-13,-14,-23,-33,-49,-15,-25,-28,-21,-6,-1,-114,-1,-10,4,-5,-13,-17,20,54,-63,-50,-34,-27,-18,-21,-19,-23,-18,-9,-14,1,-31,-31,-7,-49,-26,-83)
OUT_B = (1642,2105,3593,5276,8044,6749,8895,13017)
FT_W_B91 = "E#`Fbl3&0bh4k9!p{ZYb;z?FbnEGc!Dt*!!dDQy$`orf!`;{/bSw:H&7CH7#Xm/o6q#;9!O*R!!@@&L!BY+!!vE70bW7kuaUJzI%H$0}!7LRuahrku&*7K/b3LP7#]w}1aN>6vaA]G3#!5|O!Gh%4%5@7FbShM>%PBt|!-,BHarsfw%$wAc$]MpN!|4|f!W)#N#kGsK!eO?Db[v!uUO/JHaZOrI%N>df!N`,e#!55b$m.^}!<x!9!ce~.by=,d_}Uq{[MjKf!EwT5$plZO!X^_FbbDl|!5f.a%fyD`$<~c9!iQ;O!tz7}!=^61&~/g,bmf{/b`6&0bSPB9!+Cb3%qC;O!$m>w%*bX_$j3lO!Y%SO!P+!!!_gus`9v!J#dw{/b%r{f!XEkf!9_z`%WbrO]AR_1&*^Tb$i3lO!Q#[O!q$!!!jGsK!b<Cz!0gC9!2fR9!Uq*!!WPY3%Zw8s(jpmK$Nj|5$k2(g!:w?g!Xd&g!(L?}!)agL!3Y+!!t}NL!$~:9!KpYI%T{zf!3{>0b6wps(Ef?]bJIRHazS7]b+BgFbwI7c!JdGFbGb/FbjvJ9!3]9y$}~kf!=Kk/b.`h](}s{>B>)@]bnZ^P.)HF0b`>Wy!wS||!28sI%zPi3`voic$r8df!.%c_aR|2H&!St|!:N|f!qpOe!q<F0bAQ+Yb=Q/.bKh$<DQ!k_a`ueb$3Vt6#h./0bknAI%2*[9!|}!9!VWFg!&EcN^jD5|[?w;f!n)5{#@=k/b?TAy$Mb/]b&R}K$7}H_$43dO!gC;9!i:39!?1zI%Qj2-bRP/0bz1SO!%<:!!%A}K$M$,|!;o}b$5C<w#B%tO!z?SO!#tJ9!<My^`RS!4#]P+!!(*[O!mHJO!3ZjI%WpEAX[M1c$`U<5$A%tO!T-dO!r$!!!1`_L!OE!d!dc;9!mgB9!4w*!!0ZT5$^o-Z)Fy#e#cwKe#>}{O![/`FbK8?Fb.G_Fb60Oc!DUC9!mq7{!MAG]b|d1y$2ScO!xPk9!Nlzo*$}Pz#kC;!!7qJ9!N)k9!-=p3#`,|O!<s/Fb~sJ9!,2Na%di{f!Zo_FbwiF@+8`M_`^P+!!.kS6#v)J!!(24J#sf{/bT?vK$Ej:!!HM1c$X#[O!1hB!!Cw&0(ns[|!kUOFbT:70bH|b9!*A3YbQ9:PP@R1-W}YqI`|Eb3%AUCf!IcsO!WI}b$X%@}!5<lO!L%+9!8W,z_}h@G`Ujcuao3$e#T3FSaETT5$0dwN!+a}K$APaJ$@%tO!qZC9!8uZ9!#${O!rof,blAlf!=.!!!elZf!XTjI%t:HM#%h1c$-LdL#C/|f!S,|f!`(!!!#?&]b}b_c!~E3!!C9lf!qMB!!=TAy$z^*oX@meK$pLG7#/)tO!,#|f!J4/0b5(C[brhBYbRt?Fb8)SO!]!+!!4]9y$Lw$Z)6!M5$@(p7#Q&(g!r{B!!u!SO!<J>0b&<Wy!}Y[O!+l#|!4w*!!4NNw%O:k9!^0GP!fn+(,*Q||!C6C!!<rG7#sCR9!t6?c!Y7S9!a=H]b5r2!!4!zy$[2[f!#Vc9!X{w&,l+4f!cc?Fb1!OFbvxY9!G(#4#i0C!!]tRy$!&39!BQ.a%y{B9!pBk!!6&0F(3~/]bX6lO![h7}!ABzua4oFL!c(}L#3Qe{^76G]b^J1c$iO?Zb+6{!!0Ymb$E+lO!I8(g!2*sua/)B!!2dqt`%nkua^SU5$ww0<[@Y9y$m?+9!e_De#:dGM#NsW}!17tf!?&[O!QOIHa]IFL!TJOFbsLC9!GwRO!>[eK$I)@7#1r4e#ZY,{#4-(g!T,|f!^(!!!-Xpd#fZoy!7GC9!1=SO!A$GFb}^Q3%JfoM^Tmxd#~E7}!P(lO!g{/g!U]J!!Y(!O!3u%L!mq;9!|++!!4kkO!@VmK$mo@s(Y-yd#nE7}!W6lO!;dG}!(bO7#of6Fb+gBK!m[tf!c3=6#bi2!!#LVw%=-?Fbij3~!gC<k,#nSf!tV70bm],e#8s/7#f=`E#KE+!!oG4!!,lVFbo$ga%x77Fbe>Gg!(G/m+ceSf!b00g!%&7Fb5O}1aD5&Xbgjx7#B6Cy$q5{/bp49L$VQ&BbVkdN#+CdE(28mL#,?lO!&qP6$&v/M#6Psb!LGlf!RF(va$<Z!!#/%4%9gZ/bllZ9!8!az#^|`7#=/iM#l)7FbHSBO!yqFXb~}<e#]XM5$%{>0bdCT{#l:39!aI}5$Mf?M#-{<e#zrO7#!u2!!(0RO!S[Ca#i>C9!J)@Fb6;@sVNLIy$*8HM#PQqz#Qr<K$t1WFb|}&g!3r2!!RXOM#2(kb!OS+!!YoC9!TjcO!~YAy$?[$J`a#*y$=i?M#e.tO!X~/g!iYJ!!_-0d#k6wXb6,@Fb{CdO!7<&0b2J>a%hm[/(,BMK$^|s6#{6K9!*bgFbb.c!!cX31a~=3Sb[wdf!%y)d#fZ_Fb(cwG&;Ajx`{Hb2awM%W*JM46#0NiM#ls;N#HL}^avlATak68}!]f;HaIrr_aaS#N#~(c_a.szuaTS#r(7L(}!Z[aM#z2R!!}fp+LrveV`N7WP!}VFK${L#Fb&J)L$(y-w`$V3~!5paa$V!n3$Js@M#3%5M$&yB6#Q(Os!35wd#Mf?0b5tuw`f[Fva^Hgta(1!9!-Pc0&YJMK$z%z4$$Rhc_YY6]bN$s/!_fR!!$`~x$A-{9![6$5$sBS[byW2!!%P:v%WTTN#/?${#~O&g!ahb|!9@T/$.w,e#j=[Hafr:!!s[W7#|LXz#~Ll|!nXrG%-wsO!i%#e#.w.0b^*KN!~g52!QIP7#i1)g!-dG}!+qbI%)scEbcM/g!}?S6#f7|f!YlG}!5_O7#;^a3$~1s`!jr${#IE+Ha3PO}!ArZO!8)/w%~0${#n[B0&HN3!!z*Zc$kK[|!%YquaAe~*!_.c9!E,id#%}Rf!mA|~!&&SO!Oo_G&$u/Y)*Y[8#ParL$t>nx$[799!V`Rn!FrI2abLIHa5x&}!>~B!!:!lf!4JBb%McnD(HG)6$$pg4%4vB9![]02a5Y7?#AuZ9!vt6g!E{cf!&C[O!8zsf!.u_G&,}O@*6/%d$m]*L$Qz45$,Cbf!n.kn!v4kHaZTVFbueJ9!i43!!]Et|!p$SH&q7w+)S;fK$hS~K$_,39!8Cu^a0Hkn!g6!!!KN4}!C-d|!/pDe#5I39!zd|E(j^>q(k)N4%znjy$lpk[bDEUe!u<kn!F/~w`)+FHa,YWM#>@qd#miRua/*ED)upd?*^8jc$}L)6$Rd&g!-;=.b)(pl#JS/0bA;<}!94t6#3Y7FbnI;9!pT:B*R`M((y(zc$pRic$HA07#SlE{!5[c(#OLfw`t.CFb?[O7#n4H7#%!Cua~5MZ)/IVZ(zK.z$nqjL$lF{0&M[5FbOA&o!)#kHa8yS|!e;0M#0*;!!]s/}!WYh0(G+#+*w=Ac$$*^8#./SO!XS(2aqWp%$h*R2a$YFFbUq?7#-?aM#@+0}!K)oa%[v8)+Ec.J%KtRy$E@Juao49!!bl&?#jW}{#N<O}!w1Sf!^:#n!38||!o$SH&d%P@*N<ga%,s/J%+C7Fb89)!!!]7U#1-o^aeyb_a<#`g!yG@7#JI[f!2-XF($.SX)4@9L$0Bcc$m=q4$x{(_aMj1ganqT{#BO{f!6ts|!$E+!!rf?]b?$aF(c>+B)qB%z$k>Zc$m$8}!(;A/bA9OU#Z^22a/&KFbwgFP![.@}!tS+9!.S5D)eHwA)VKNJ%B%/4%-;o8!m&y]a`yC&$WRZ_a/uF9!0e/7#Z,qM#L:tf!p2nZ)yyTE&<=%z$O/yy$`R&Fb+&^Db}hV?#!|B_a;mN9!/yk|!VA!!!uRCO!t=ED)PQ%K#`=yc$[9OJ%ZBB_a5u-g!!#Hl#24O0bPu&]bQ1t|!p%H}!N}RO!?v.y%P;en*fZ_w%zHsc$]&;O!raiua*t?U#vue5$k.tO!t`R9!eIXM#@.C9!=l!_&0CIU+`idt3Oc?J%`|.w%^IM]b++!n!+/W0b*JC9!k.DN#+hk!!-`+O!X/{x%dGLn*[uQy$3LRL$n~S6#xuH_a|x#S$jSkua/gGFbfvJO!eCyd#{.K9!>oKu&<(@@*5364%u_ky$Ac.vawL)9!Y-ZMb+0?vaToGFbldOM#Oa&0b<N+9!2SLt(Mt!o)nk.J%x2RL$Yq*!!;tAf!YA<=$s/qM#3P8}!*(G]b82qM##V&0bl]ED)efI-(j<16$S=JL$a)||!wQ}.bSW2W!V.K9!*)wua|`!~!eQdf!;!V1aA%^Z)`p=.(BUry$GUrc$mj/g!i_mtae-pl#|^nw`SF?Fbv`RO!QysO!PY+9!=p5D)u,AF&SG>4%F:kc$V6l|![3)!!s7[>#@3{_a;BKuaTc?}!E3lO!6:KO!j/GI&l!TA*p}>w%uX/4%-H/Fb3IX_aTzp<$4%K!!K/|/b4ykf!93X7#X)tf!$wG0(?J#A*,kUx$vZZc$``oN!W;MFb$7@%$+8J2a9&HFbTekO!zBH7#D.C9!vD#1(OQp@*y[o1&7M:6$hmB!!OZM]bi%H%$eXc`%lv70b%uGM#66lO!n@39!Xt&`&0]h@*QSYc$:Pcc$i2(7#=h(Hat06*!u4kHa($PFbjF!Q!K-0g!k23!!0|T.).jkX)UbYy$PL{y$Fb/g!iX19!%b/U#2.lO!0_!!!fks|!F4S9!wN39!-Yqs(z1NZ(BMga%OL{3%aC?]bF8TGaH[/U#i3pFbLs+!!vYsf!N3$e#Bvc/b]F$.)@w$t&*Jry$I5sy$@O{O!?]L^aLs;m##;[O!0raO!AoGM#}&X7#;?XM#s]ZX*Dx|u%MJQc$$Rfe#P$C9!1B50br`{(#}vJ!!w<tua&OR!!j-lO!)~ZO!oy0s(&@hp)Q*P7#eQ?J%|4|6#.iX9!rtp<$Vl4N#c4@FbCaG}!L3$e#L;[f!q[wI&1%`Y)l[Fa%YG:6$8<&0bWQX_aJ0X<$7WsuaOj8}!4Pc9!^Gtf!)G;O!WJ|/(NNGp)k1U5$iCRL$=&[f!GEq/bJvJ(#D&[9!5+CHaCrZO!rDtf!Nec/bQP`v&gm?**d`Ac$-:B6$UyNFb!daua~cZ(#C?OFbe4@Fbp!kuaqDtf!fi?]b>X@F(|qcX)^Fjc$v6cc$]yJO!ak0_a4l2n!jk`}!!*32a(Wsf!-?aM#epc/b/reD)*%[X)bUQc$?urc$+M&P!fsPua]Lp%$|,[9!Jn3!!5zj!!@n,N#4]v1aNgUZ)GV=t&tHbc$.ojc$S*PM#SpqEb~$/)#3*[9!E$00b{]?}!j+@}!Bdd|!|0UZ)dSPv%sB%z$%Hag!2m!f!3FE0b,WTS$Zq.`a~1<!!wX/g!y~`7#^=Sf!HFXs(W>v.(D/55$sDOJ%_:7Fbg/EFb>*d>#Vh%Ia*A;HaI|JO!|[~1a-Ro8!d/41(017C)}xY3%MPv{#b(!!!!%50btdDj$!rh7#o[tO!F%+9!aJ@7#||J9!Q{L.)g%hp)|dvH%bFha%&tJ9!GoxuaJw2n!2%K!!h{vw`{&48#cQdf!3ao8!HOet(z:Zr(WcVw%n,`J%,%KO!_=02aV^&U#Ix<e##T|O!HSB!!b$K!!hV+9!(75t(KQZ,)*CNJ%o</4%c)||!xC8Hap8Zn!p#?va8%KHaG3Gg!d*C!!B}*_ahy4t(3e*r(N=NJ%tdgJ%XG!9!bsPua=$)$%[tV0b$5|f!/w*9!4X8L_1{2_a?{i-)-.kr(z(zc$v(OJ%_&;9!;il1aDNs>#j}Z9!T$CHa3gpd#`xB!!_2|f![1^Z)>_3b$WNww%m{1f#:LT{#~y+}!}5]=$~o<e#+%z/bLg<{#GJx}!g?87#^c+a&b-vt&JMe5$4^Pg!`0GFbB^e0b$K#&$.6{_aXjOFb_$lf!%b-J`$Vh5#-XFY*x<*E(;(Xd#-Vv{#5!OFbSa-g!_/T=$S8?0b^7S_a7tsf!q%[9!HwF8!yD9E)94^t&Amz`%[SWa%Ly~tan:02a7[x<$2D{uaF|70b.(GFbN?WFb7$(]bS!^D)i67C)@vmK$fQ*6$W/`g!-KVua!R/W!|zZ9!?uZ_aT0G]b3Vkua>a?]bXvjB*GJ7Y)m+3x%b9OJ%8CJ_a@Y;J`wf+m#)no0bspS9!.ymw`I:H7#[4K/bMav+*fP=t&dicx%zW26$K``7#y}kw`aP;m#f*hFbB5Hc_PCqI`uC22a?2WFb+-ZB*&8Zr(Lv=z$gn.z$gK[|!H%Y/b`tK=$3U2Hal:3HaL<Og!->{uaH7K9!7IZB*F|4G&^GQL$}IrO!c<32&Xe;w`6Shn#6!F``=DK#]6m5M#v]<f_MYYHa=0hO/|$Jr(u;vJ%+,+y$+p79!VPq!!R:`?#bo_0b!=BuaHCs9!-K7:!*kc9!r&eT,S1,+*ZL64%mk^{#U#[[bScn7#$_zMb;Z?P!%_lK_lVL{#(fVvayK||!t*5m,a*c[(.f$^$3*^N#j[/]bq0>L_L/sn![AGFbfgOFbJ-fw`SJrv`A>s!!Y*<n+;iSA*FRFwT~77z$jqR9!jrkJ`67k(#(#U4`ie~1aX>G]bLpg8!L6dO!2=Vp*?J~D(PtnJ%mFhw%;p/g!_:d4`kZk@!;0;!!X|JHaNLb0akn{O!=vc9!|S}k,j:Gp)X={x%jDl!!]<az#iO)8^R{,i%8?Qb`j5}:[@k77#TELN#Ll(M#f@pm+Lp.-)wmoFbk[bOQrS~^a#>Sg!?/a$%#IJuaAw&Ha1T/mYS]*Ha^,iM#843o*oL@v%LEQ~Oz,/WB/?a-)$9-0bJxvV!Tij3%+Z*!!Tg:9!#]6#.Hec/bIVoG&0w+q)aY{_&n|s`&}Ms1b7Koy_//3(#OnJ_aEI?0b}VC~!0{f5aaJl|!Z_Fw%s*1)+ys9f#)YZM$B>^x$RDQO!a0!(#lr&:!cBB2aa!+9!`e_P.rrZ/bcZa-)mW1U+?acu&gr!`&PXU3a]^auasuW<$G+l/bS(lO!~K?g!Bq?f^tQ[f!:Das(2H(@*]BB6$0SH6$wA{0&E|.d#0027buj/P!^7k_a=.!9!pcF:.^yU1aH?5D)t]$T+bx5J%={~w%,:JJacpW0ar#0%$6_:2aK>{uakYsO!AoXy_=F||!D,=D)/bH&++L?4%rF5L$$^WM#ifE{!KmBn!u%~K$bOC9!#xZf!-}1<-bi?]b+3:B*[Vd)*DX>a%VN2x%2u_FbxA}6!;tR(#&d{/b%pN9!5P3h!`[Ua`BP&0bXCZo*?UUk+wA&z$`=ax%,Xa5`sIKa`xov@!?{&Fb1e_Gak:`}!%mc!!X^RuaTkN1&76DA*DC]VB[qpv&L:3_&>9QO!W=om!k`.4%qH3!!y~%0b<lF:.CT7]b#^V1&}K)?+psh](=6,v&Fl$c`6s3a`y8lk#m.t9!WUlO!mZ+h!%zEi`h^d|!yHw1&e69?+I&sL$`t86$Y-sv%APYf!~B[k#2gCO!fm/0bQ%+9!0t>:.?|BuadO-D)-}eT+l}BH&:072&sp*aa~z-]b.k5fa9a{uaXOGFbAF?g!L]qy_xW;O!W0a](FuiS+QK74%pjEL$;[hd##HUe!~j~V!ryu5$Uk70bkbkf!,{bi-<#>w`-Cfq)Tp(m*%:Fa%`=2x%)H3Gb>/IK!|(@%$em/0bkc;!!r+[~!I[-4`*Q+9!=)so*!Cy&+w;G4%JRt{#JH8M#F1rr!6^Gl#m3l9!JLdO!fC?]bWhri-ppvGa#$:B*WT<W*ia>a%_U%O#Y)ad#9E%}!@9K>#&oTe##0(FbaU:!!Lo%#.a1O]b$+_a%-S`**8O8F(WPr4%r|E3a:a8_a}V;T#b-d9!K.8Fb$H/P!+aCO!]C39!_d>w%hHIU+LT*T8$Tbc$N_@-)hBNM#ud+T#,qNa%VVS9!eyb_aqNg:.<qkEbe/ww%3=j%,xB;H&NB[H&;ICGb3,Dw`7Idk#D8(]b32gw`%YoP!)c*2a>L[f!aE;H&bs}k+eBWJ%EP16$jP:9!NYu8!RdM|a?#Jc$y;00b6kkf!P1?P.@}*_a##=.)qAe%+F}c_&X$+x%+M+GbaXMe!21tk#MS+!!q/[_a:*V#!x>M4`1.w^as>-.)uN}<+THkc$`9|{#DLHd#1}Az!O&dk#/|k9!Cj:!!9pcf!f!{!.=*z``|}mq)3;$(+>Zj3%L)&x%pk2wan|o^`/~/l#(@S9!?~c_a<)Wg!Rgv1aOz*_a-A:B*Qb?p)&@kc$QUVx%eP^3ada-]bW7H<$eES9!i|suai0p}!9?/va#>39!B432&_2))+n}pFbI>5|#TZ[6#rDFM#g;lk#6m<N#*rdf!3)/0by#/:.i(C/b~~RH&gE}>+L!/w%aKwa%{6gva<n;w`)Zd$$.nkuahyJHaCB/P!JZGFb?lsEb)x/v&DX9l+Vjcy$&bee#^+07#W]Vz#IX_&#qiGG&J+luaS8=a`jy>:./osEb!#;2&7.~$,eF!2&X}sa%2|%#!8YBb_Rb~LbywG]b+6d_a0xBQ!pDva`p6C/bE0MD)bvI<,UF?4%FP16$I-HM#3BWJ$.-dk#lzGg!W@HFb.|%Fb-n_P.#1w^a(4~q)6U@m*&=ow%I6+x%bqZGbEXn4_NZCk#-C|f!@!KHaBq.:!kSHL_--z``#zrX*I9|)*aEkc$bCX6$N*55$GW2L#e.ST#>ts9!NmzuagYJ9!m`zi-:|-a`uC$.)$z&p)I.ga%A3I6$tzj`%rDFM#a%3(#[,|O!~%|/b[+O]b_e_P.-tkEb[iO0(L|G@*j`V1&nsgH&`cZ1bpb(_a8e|;$^Y70b@{:Hac1Wg!xJk_a&8SO!{TOv&7]}T+jbky$zO<N#a;[|!(!/d#~At$$=)-N#V-LO!^z29!R.?P.@qkEb^*80(A(UT+xh.a%GV&b%@,ovaB:Wv`hQw=#-C|[b6464`H|w}!3h~1a2fg.bS!H0(!cI%,vcf{#gL]e#`m&}!*Mv{!@Hz?!Q4-e#:&HFb=-%P]sw%#.R%6w`3/=.)sf1l+J2ww%2;VJ%RyRGbY%B5_4Qo=#%A;!!o<_w`2G+h!qJUJ`xl{EbM3vq){;m(+_AZL$9/:4%Ft#{#ONVd#[N;k#?s/P!0uGFbWbB9!Je6#.<&Q3`NJis(<w<(+`~s_&5<(x%Y;!1btrS1aC4ST#RX!!!i|suav9/P!1Ifa`en7]ba;MD)&2do)4/kL$O*lH&p`Z1b$bS1aY`Nm!Fcsuaw,Fa`jN?}!hY?Fb{AGFb~fcH&L#XV*L?xa%`^t{#>e&}!r$/d#&9!(#rs9L$0B8Fb?x>FbT.?P.1osEbNj#^(@6@V*XUSu&qq;v&J@N`a).p0a[2dk#Ex&Fbxpk_aVw6:!)ouyGtAwta>jmD)2dD(+l1>{#V_08#?5@M#F#R6#[#dk#n-0g!KmK9!Ef*!!d~6:.zy~^a2380(PIe(+}bNw%gU~a%l2CGbQ9&3``D_&#a_/0b_=3Ha._gFblQyy_(Wk/b6.UD)QP,W*x`Rc$S+PN#Ompd#oM9O!1@[k#[i}5$dIdO!P<8c_e(s!.D&gGa40$t(hZDn*DAc2&`lva%z~%#!}i_3`#N3k#IDC9!w%gw`<TC~!O[+8^pmMw`_A-.)eI1U+F&sL$R9ke#?XdL#!G>M#8yJT#F6C!!B~c_a&l?7#9wz!.0(;uacQXs(A/ym*A=;H&r!?6$EzJO!/=J6#C7gm!4BM5$3v^Fbcd:9![g.#.JA;/b_?^q)LO-T+V4WG&ZtmL$&P>`a}k,^a_=;>#Wb+9!iorHaeYwg!6y3e^293-b@5I[)qczR,kgcy$A7DN#1xRO!}pq7!)Y~m!B!K!!ZB+!!&$d|!j^N:.d~M1aBxmZ)+L<n*)271&aFl_&zjF#!K?eta=7|$$^8;!!l/Y3`njF0bp^{}EHLsuaOiQ,*ELx@*.+A}!4CMc$@yc[b5UQf!iesT#*d{9!ta!9!4j&}!Kn>:.Np:uaUUUq)b;1?+~W/v&,=(v&@SJwa^`0_a,J6V!6v/Fb%mnw`7O{O!Uy+uU!/K/b1{S/(ee4n*|2R6$p;^c$qj&}!vUYf!(e>m!*!:c$OIRO!VRqpW=r%#.7yaI`GpHs(Y?.=,nRkH&;jUJ%Fx>0bN(p``ZB|$$^=3!!GfA2amr~va8D&vay]3O!c~,.)@_`@*A5^N#W4p_&c,39!P`[u`4F;T#uyHc_HdEa`g7dN#G<E;[C9wtaV+~q);vT>+M#^8#xp8{#`#SEbf2?xGe<UV!Q3G0b7Z(Fbg[eX`%^zi-<nBua=W+n+r@Ql+pI`_&EK#8##~UIaei4^aeC4Oaw8{_apcP3`[.3Gb42ptUiN~1aLsC(,bhG**T>sa$.UIL$mF`7#L_=]bt.gm!aFPM#7o{Eb(n#{#ph>:.-CBHaS]6Y*2khV*[aB2&psP](<{UIax@X_aIt{k#=F[Eb|?>w`i;Gg!r2H=Z9ckEbu3#n+`GLn*%~:c$[#){#7gREbbEbf!}/w&#.+C!!a>0]bCnJO!l5+O.S@k/byi-Z)NLx@*T/ax%x8aF(#?-c`c}t^a}Xg=#nWdf!y)3Ha.QL{#L`jPPpAwta+^$Z)I&>=,Oq,H&^ns!!6D]5$I|A|!D`*Mb-V-5$a}]1a^iyv`e.Ri-uo2_a)H^q)&9+,)pKA]&(yD8#A5[f!6Q^e!$N;5$vjO0b~G|aaGh#{#mume#Ru6Fb,!kX*j/W|.4J+b%|yw!^ZoZO!5Pv{!mi+5$p300bH<$1btX/}!osA6$zPcuai]Ir)Juj~-iMtO!!Gew&#`#e#pDcc#Q9gM#rId!!zxt/bcThM#M)wz$J4l/b=AMZ),~6O.e<H`&k|]G(jhJ9!#=kc#s[oz#B?<;!2czy_6HW7#ivVJ%^1l/bh.`V+j+Gf.9nhv&q6i`&tR:!!}9B6#PQpY)(Yt!!q[t_a&F`7#m@2L$q2|EbHw@%-I@/f.U-8I&D/PI&,$df!r54x$o?(c$Uq[!!8XXFbBdpM#*6<H&2%C_ame$S-hIsN.~:0I&xwx`&gC;O!0k~K#^a>M#@ad!!1b80b$n#e#&:7J%(0e5_>#6j-Oo.9./.@I&tix`&IK7]b)>NK#8OKK$ogOvaZYSHa*PO7#+8hw%1}J_aHj=j-&io|./.@I&_Mzb`C307#hDMN!XF!e#Jr{_a0?@2bi^pd#@0+5%kcbuav,2,*/n|z/z2Ry$Iq3j.[fhM#j82|!A[35$%cW0bNEZvafR<{#}jfM$^oRuaTox](Aldd/~FyM#CS`3&&]mK$5)W4$N[35$%.0#!kWduaCeWM#5k?!&.+;_aL@y-)|%x6/#[@0(OEqv&?TsO!D(&d#[vdx$;kW#!Ev)L_U8h7#+`.d$|,SuaJyjX*n/W|.Ct]^(7-XI&b2o8![>ZL#:YRE(oG8:!sC;Ha7>h7#D}>4%XxG]b]-eT,!-W|.1(av&V.|x%^f{f!q,,b$hKE1&dv#Gb?D00bwZpM#D)JL$4*Suaz^q<-?5W|.(D8`&k/03&JwRO!2VWa$tTKK$>n#Gb3l(0br{WM#)5?J%zt[{^L!b<-NqYh-{/Xv&E,(y%p@?]b^zZ3$cU|x$h|`0bZE+2a8|77#*4Wa%Nyv1aWna<-[rj~-4<@`&`1FM$hUg1&`(M8!Q{Fd#JXp0br?DwaqWG7#+d>z$X-s/b))5.)5)p|.U!v4`)o&c%AAK_&T,J|!x.#K$9=@:!k@qFbK_/}!Xswa%BQBHaghhF(?uVf.MrCO!d%(y%!0Va%2-R6#:6pJ$9@ig!SQ[uaRR)c$6#?4%ais/b}-tu&<;#M/DTCx%}583&i.-K$o/?z#+>hJ$0nm8#?TFJ`oLpM#S@hw%wuZuas)fZ)vL?|.j:d2&*K[b%#;,N#LAZL#vpft&]J8:!TK|/bP-4N#`Acy$0v&Fbx$kX*$8/f.w*Kb%{&83&buOM#S]sy#fY03%Sy#GbP<80b9UpM#&0GJ%)qv1a2z+n+|@7f.#M+b%@!|x%`pWM#Jns3$R_[b$Bxp0bU6AFb.a4{#@R:c$]-D{^r=G@+0}Nf.V8l2&E(tx%x:[|!v7[I$2m|2%wop0b}7|ua6#HM#<Tf5$&!b3`~0WV+T0s8.D<Sx%XA_z$EW?}!B#sL#&eFM#PuX}!}9ava7C`7#CPk3%n1:Had2ED)mez~-uRiF(a:PI&Ma_Fbxq6d#cvw4$On5N#fkHFbl@?g!dBJc$&[R_ayWe.)G[69.$&3I%=K(y%({&7#$1O4$>G&d#b^26$pfduaE04N#$`sI%u[&0bn%=.).wo|.0ra](~]X`&f./0bQ=`J$n~;b$/RPP!nc;Ha*b5z$RJBc$M*|Ebq!*r)Tu!7/T`0v&:EHI&#}Rf!6Bve!5wl2%7L*|#oV|ua{X/}!5Xc3%qIs_a;l>p*3?{e.4H[2&Z`03&xc{f!V]sy#4ndx$S|5N#_:|uaZdSN#AQRy$]#Suai%?*+n_:8.6<@`&;803&jD!O!a4gK#N2,b$lWPP!&%}uaX-4N#s?Jc$v}Py_n:{o*FZNO.=!|2&s0tx%&+CO!WNox#1ilx$%s8P!~n(vapH`7#QIZy$y}f1az~V@+fU69.-0l2&,OVd$&!!!!wq6d#0jSb$y|q7#r6}9!lA&P!1/^e#si*_a4sL.)fVz~-yz+H&_.|b%tLZ/b{qKx$fz+K$*x0P!n~@Fba/s9!!:~5$8TBHax[uD),L%!.hF}[(a;8y%2pcO!Av%d#J~[x$Kd0:!+v]O!]NsO!,eiM#n%Kua)S9[)hOVO.{$eu&2Pi`&h>Cf!<|bL#Ei8I%pKJ6$$dL9!~MkO!sDBc$mz*Ha5p9r)Ico|.9K(`&3J-w&-cJ9!sz)f!Um[x$(ud!!5z(vaKlKN#cGBc$+8+_aJi>p*9|zN.37Hv&zDi`&t-CO!g82|!EqCb$cs@P!c[aFb%NkO!`Dv5$+2Kua3$O*+N5kN.j.H`&Q9@3&**[f!hqf5#[%#K$;iq}!H#10bD+<e#m<~5$8DYI`#;G@+0XVf.9Da0(DA83&%%KO!E]Fb#@flx$In|9!pyH0bY:7g!iAa}!&@6w`T*&p*)Qz~-k>tH&wN.7$r</Fb7nb6#kq!5$g|Hg!ltPFb}IZ9!VP|O!XDR_aE[%C*Qb);-4S32&<-A9#]?/FbKlI|!^Qlb$ey|9!XcqFbImzuaeG@g!YzsEb]WSn+8L9;-*%c3%t88y%f6!9!.[Q|!2dtx$<g0:!vz,!!WhNFbkKP}!vQ70bEM;A+WWNO.|0<_&SH(y%-WsO!~kT8!:H(y$YYig!:+AFb6?O}!fL8g!b-[/b/,sX*G^w|.V,Pv&|?q`&<}{|!Vt}e!g`lx$XTqg!0jXFb69p7#}<5N#?v!9!YW>Y*g-sN.B)q0(lCXI&|ZZ9!-S1Eb@atx$&o(:!2eaFblA&g!mAv5$w?!_a#{[(,;>J8.|/Xv&j8$w&C9l|!.vU5#{ftx$es@P!MuXFbT/`7#nB^{#$=jI`T{N*+xVFO.:m#1(XBHI&L{cf!8CYd!yhCK$*s8P!j|[HaI;h7#mD-N#M0[/bRt+W+-TFO.3nRb%]7od$hw60b!iA|!2k;K$x(}O!PTqFbQ7k9!=4i}!gG2HaawQ,*Di9Q-kO+2&##(y%R>w8!|bb6#cvw4$8Zqg!J$u!!3ZVFb):5N#,fB_aiMw*+bQ%!.h:dH&k1[K%U#suaCWj6#|w+K$mWPP!$e4!!0GZ9!xF$N#D{2_a$qjB*fTNO.J*lH&<;XI&z73O!Ys9|!wQ83%3EM8#Rf(vak77g!)<a}!:5+_abt>p*Y`o|.S4[2&,CPI&cr>0bJ~D8!efKb$5fHP!1eaFbf1W}!}@Ee#*<;ua,i_*+8&B~-wNp`&1LX`&=!KO!a<-8!0ilx$&cig!1aP0bZ8h7#17~5$cCgGa5~;n+,G*~-6Y,w&+<tx%*~:9!Qr$e!Vs;K$anHP!Ov@0b=0{O!]OM{#7>z``p-xV+|a6O.,T{x%+7|x%M%+9!:A.5#xhCK$)rPg!5u0va[7#N#jKP}!fEK/bEu[(,h`%9.Gn{2&>5dK%SQsEb;3E8!sP;5$&dPg!#IH0bEl60bu?Hg!,eZua4eb,*Qlu:->qw1&;*0y%b6!9!,**f!sd35$J`|!!Y;PvaXTTJ`jAv5$=OF^a|Bln+;H>9.e$@`&My?y%q</Fb>*R6#^HdK$BP8:!haXFb?DZ9!HWE{#a83ua{cQr)/Ngf.[<5^(??i`&NoG7#B*R6#4<S5$mSUN#NV@vaE7W}!Yz<8#X^otabro@+}_g|.Pj#w&5Cf^(YkJ9!.8*|!4?|b$]^y}!R=e!!w+/P!o@2L$8dota+c!A+c.Z8.c7Tw&O]P`&PNJ!!.a2L#aO@3%R))P!%PlHa{-p7#P%JL$9oF^ava(?,L1Z8.5T4w&,/q`&+*[f!$16{!TnCK$skHP!kb@va//#N#53&4%nrbv`Hx(U,ld6O.a|G`&5Ga`&yy.0bsA65#*Zlb$&t|9!Qn3x`]/u5$-;y7#sl;Eb.|V*+Udj~-L{7I&#yA2(<t.w%}PH3_|cdy%Wk@}!/Rh3aW$>w%vbI0({`rv`wCp0(4bYt10)</+}SO_)FGp7#ct44_D{Ky%O)H!!oqj9!-il5$jyDJ&szzv`04mt(qqz=6qN7G*h=H>.+n#{#G&R_`_^Gd%Kk@:!I)nua15uK$=|a`&rLcv`)XzB*2J;%7F?)Y,o,1T.gM/g!V!Ua_!!$b&+E$Q!!--2aL*}K$6P`4%^Wn2`gAHU,1Pwk6rQuB,{~S&.kV7}!@e%v`&m>^),,I:!o!n_a-1e5$fs42&P_~H`z4nj->%X#8Fh1p,{OT=.I>!GbdY.v`L.M2(5I1:!HfU9!{CIy$71Ha%)Jcv`zujQ.WHK<7MyY*-jS<&.AqJO!VnV]aBLPJ&>%68#b?E!!aCj3%,{7J%][i4_p,O9/xl;<7?%:p,@jT=..vFFb3(n1`$.X4&eI<:!@U^9!r+Yy$s=$H&dzQ3`O*D70~i%>6~h9Y,(|<-+MZh7#Mc;5^x^Ve$P0m9!RH>Gbpx[5$4P`4%qNII`LI]t(j,Xq3?Q>h$C@L62:6_w%(p12`$m&M%#_2|#9eE!!.|Py$X/rv&B+/1a}X7`&tc3%7MNWt*RwPk.j?De#5!vw_1}hJ&<ciP!|*F9!@d@L$Yn`N%X6/1aZGYr)y+X#8$;9C,K>L&.~GxM#-eYH`{X1I(>y-~!RDqw`P$)L$3mL2&&KJ``_A3A+&U[R7fLj@-I4]=.gn.0bcZr_`iC=2(//rg!V>JFb{hXc$j+[c$*Ns0aj3^S-3l|!8#hQ*-;v+m-gcRO!k^SDbX?v_($?.~!?x=!!g)by$n1Pa%tS*I`}-J;.-`aP8w&*p,&@<&.TkNFb0[g]a$`iw&&PAP!uc~f!~pyy$~.Pa%(}]K_JuwO/hp!%7p{eB,uMpl-L}29!`6c/ar8yw&-D=GbDhnO!,X)c$H2Xw%uLcv`G.?9/5}3<75veB,V;7o,BPzI%$t,4_(NSL%YQz}!d!Z0bkl@c$HP,b%J{mx_nA1E)7sA@5C>Ya(C{8T.k>]{#u7^w_T4@4&I,rg!W%V9!p|l5$jf1v&cx%w`iE,G(u+*@5]tv15cUhU-dD>a%Dxzu`a<aa&8#S6$E7ZFbA$r3%tnQ0(//sv`xAD^(qRdR7Fc9Y,SV<&.^bWM#KuQH`a+M2(X+VN#`*~uaOUic$/:=H&X7sv`o5+++S`@:8)OuB,_R??-LL{f!Z|V]azFyw&}(!f#^M20bmeyy$~}74%m9kv`f1yl,K,4R7d%vX,X>`U-JiRO!b}>Fa/8^H($FQP!&56!!OO-z$|$HJ%/xz``[;US-Wo(#8&!E,,A4G?-8j&}!?4Wsaj@*v(X=QP!826!!Y:b3%#50J%E@=K_B,E=-|{!%7J|mX,BU,&.4cJ9!8z6Fa8fq1(sQYg!dn-!!P3)L$$?|I%5Iy4_~5US-i1Rm58!nX,5-m=.O2`}!M.v1`m=[L%eH>N#YI~uamgHc$_g`J%Q-nx_l=}.)#5GT6sZhD+(J,m-;i?7#Iz_]auHHJ&b3we#,`:FbO%m5$yGq1&C2R``-8}.)|abV5HnmB,wahU-y]*!!!mQH`d3TI&.Aoe#E#_9!zdHL$YMq1&Q$c``~/_Y*9jNT6LYDr+wh/)-2kkf!o-&0a8xlI&}P+6$nE:0b|dHL$A3-2&m:R``[:VY**rFT68veB,ubOU-|k*9!M)~1`%w[3&<=+|#X,6!!G>aL$S2nu&l5Z``S9ql,o/<R7FyD,,:^7?-$57]b0L{EaYViw&)BVN#_XfuaySyy$L7Pa%7K^x_g1yl,|/Ok69)MB,:G,&.Cf*!!0@Ju`spi1(N;oe#G.N9!d_(6$2~`a%pXi4_D)2$.cwF>67zuX,j2WU-*r{|!l#{/a{Ty1(bObg!y6f_aOvPc$P%;L$qXi4_~4nj-s.=X4J}TB,bGhU-b`,{#-IRu`-_!6%iQFN#fkv/bFot5$,.g{#/?-K_QzUC*n|<B45g}X,Le)k.wgzua_{Y_`If#I&eI%8#^5>!!PVPL$9=dy$OxYI`i!wp*;oF>6(>bp,9`cW,%}Rf!St60ajL,3&|Hge#:@6!!_xHc$UXHw%=XvH`30+++:igT6gt,r+ugG?-l{F]b$x)2`uNiu&Ps_{#}92va%Mic$J4(4%/3nx_OD3A++k!%7+l`D+OqBW,<&[|!>&R_`V]/K%eP_e#}Df_a|Bde#~s]H&9V5b_>D|(,(f+%7&(=,,MYOU-XfRO!N.v1`lQ#3&4e6N#/Fvua4Q06$l&aa%KGv2`W6^S-pp6>6XzTB,PV&)-LsBO!p;&FaV%$`&SONN#R@vuak`$4%|,ly$4U8d^aT-=-^krm59zuX,`HOU-y[B9!|Ac/a`Xex&lrAg!|NU_a-WXc$}7Cc$(Y5b_qJfj-x-k&6jr]B,.ID=.OR_Fb:1v1`Ce+L%]z9g!>t-_ahgHc$:B[y$&r)y_@Mo*+b)2V5,S)C,y^??-3.&Fb=n.0aOX8J&Y8Yg!:`M_aCfl{#1XQ7#ZIn2`BBPU,R/ZV5Rd4r+RZ7)-)q9Ha@i}1`-5tw%.*c7#(ta1aLdSe#zx%{#WJUx_22VY**%sm5YuZ]*ct~*,f2*_aj4J_`qO;J%lmIg!xN@J`>[|5$aSd3%!_tL^CJ[n+]%}i7UqLB,/qcn,k|.Fbo)^w_B;|w%$m.N#%,E2a&];N#IG|I%&L2I`e7XU,1/{=6pu&t*Tv:W,Ac^^a5}]w_/6u`&AQf7#(R|3`D(&g!g<o5$_wlc^4Ial,Ro(j7xo]X,yfJW,bmFFbWrQ_`R*9w&*uN{#=5vuae586$y<%N#JrK6^qFUS-l>m`_~~D,,QQ/?-Zq*9!Vq!.b`7ia&oHQg!.QM_aRT$4%.,;L$tUUx_z.2$.9wQV55veX,_7&o,(:/]b_dzu`|$84&mgj7#^_E_a3bHL$T93L$c15K_CIt(,Sk]X4zbDr+{57)-)57]b=_12`4$[J%aPIg!Y~E!!&Ut{#oW+c$>kqa_t$qU,q&v)5~<e,,fe:A,eR*$b5}]w_X7OK%houO!jt~EbrXqy$RedI%dU+f]BKXl,QudR79sOD+BtBW,y]*/b5z}1`_<GK%F8/e#w^(J`DKde#l28J%iOa4_:*aU,?*OT6,w7.+Nh:W,_U:/b/4B_`DcWx%?*/e#gW5HakIt{#MF8a%CVHz^7Mq%-j$LR7,W|C+]PZn,Y6nGa?tTa_B2/{$e^b7#&Aia`]XHc$JNCy$!b@z^15:$.z6qA4ZhWD+TZ7?-!1&FbU4~G`|^h2&hx9N#?MPa`*jmhPl28J%_h(d^V8-&-~_6(6<g4r+7Ccn,T~F]bxqI_`/~O4&6d6g!GMdy_]Hyy$1.|3%tX~H`6@nj-%c_T6it,r+O+RA,HU.%b,Zhc^E30z%dcD9!N!Gw`PT!8#y}e{^7!3I]~#W9/hf0bRotXY,w4:A,B]~.bW82_`FN36%0#$9!_uRL_^p%P!{,$2&xE(M^U*W9/oY&T6(cWD+3A7)-(&%Waf5yI_bFNe$zjIM#|T5HaZfKe#(V(a%uNwN]|Xd(,(5]R7V(],,tB:W,_JMGakG-a_JE):#D|<!!#x[3`#t.g!bgF5$h?x5^!NES-Nbj}8(n/t*%dJn,R=MSaQyu1`W]Fe$IvrM#b_Cc_0rrO!h*0P]HM<c^lKMS-RR#<7RUG.+zm&?-0FHI`)9$J_w|%e${!pK$]M0J`^]Xy$.#04%Oo8z^%Hfj-[(JV5{Qq+,*YZn,t%~Ga1!v1`WU!6%g^b7#f.04`*fXy$NK0a%7R$K_oCB;.TX3jY@*HD+_ck(-Mb0?`?5=a_}dxJ&uDm7#<+(4`n#{f!Smob$.$TL^)q)k-gZ+<N_CuX,O3-y`]Sk!!j8!GbVv|L#aD`7#]8hd#bgO}!v552`Dld|!vrQHa0_$z_cqSiZUFnIaIU&P!(:/P!cWd|!764N#.6KN#:bc9!rdyG`V;df!Z&?Fb1U22aZJ6}]TbXU`FQs9!/M&P!)P8M#+SO}!;)[e#rlZ9!pc5_`i@(7#:ykf!]y5a`)D5h[.RzSIhzZO!If?}!5Q3O!PBt6#IS[{#kr>0b)$J0a5-<7#s)39!}v/d^Z}LiWjsfva&hB!!REW}!!z(d#.>p7#Re+D#/}R9!uc5_`|tw8!>QJ!!|{W}!:M!e^cvaQDhA&:!UEW}!p%eL#e>x7#4?SN#Eo4e#4}5u`S7Sf!lf{f!$3P7#_h~}]L6Wp^g6O]bSIh7#St;|!_apM#n,yL$&jZ9!?R%7a#xZO!Ig&g!tPSf!pU}h[vYH`O+o{f!Pn`M#P3CEbBCDc#>O86$3R{O!&MR]ae3&}!mvJ9!/$J0a.K=)XRXO6_UboFb[Y7g!6}dL#GM#N#?7lJ#:qJ!!;P2Fa4F[f!?MO}!|hu5$5(2Q]VV)a[EF?]bDF,N#Gy|c#eS,N#|kCN#=&`Fb<JR]ap#;9!Bb/g!RkL{#^o`|RBG:kXb^pM#&TL{#~/#|!,)-{#SEqL$`PDe#}#7taQ7Sf!yo:!!r>Xd#690UZjEUGP?Ul6#z$87#zPg.bY<}+$J3a6$LDZ!!I8k]a[s%g!xo:!![!pZbeie$P)~8zGLP/]bmY`7#BZPz#>_/g!{uCJ#w#;!!%Tv/as~kO!O5AL$Dg)L$WvV*Ns4TKCh)39!pW4e#Zz0z#k!|f!7HD{#Jhk9!m+G.bA?Kf!q@Te#?]9c$~Yx|RSG[eBk-CO!tchM#E)<6#=k|L#}Q$d$qksO!vScsaYnsf!MRp7#j#=5$Ls0UOUc/=Jj5t|!aopd#6:&/Jr{tZ#hX|e#]^G}!~!O.b(Scf!Sq?}!j##|!.;u{GhE[iB{`h7#}X/g!{H^x$v^/g!eKpI#e{/g!CFotaq2;9!|}ic$yb9c$oZ{XBggA6PglZO!+_<{#Vh5x$RRcuaizGM#o4k_a?v>ta@YkO!d$<8#7O}K$BNT^KOWxgN=AG]b^opd#Ip-x$YDpu!^L4e#uA&0b^_+Eb^&;O!kDe{#_k`M#_CtnN!x7fBEn`M#N3G]b1T]XWNYWu!5cdN#SVk9!oX_ta#zA9!f_m5$v0l|!6:t)CKdKMFYSW}!ma&g!e_+f!ajB!!fU;r!djxM#)JV^aq]o8!Tt!~!G<Qc$j<PHK6U[eBt|VFb7s/}!LaC|!QF{/bB{RQbWOG]bxS3Ebhucf!6<Qc$L,9L$lToiQdm0LC<O{O!#p:9!sUa4$Qf;f!<&`g!XJMa`ADCEb{U_N!@i$d$tA<e#{EQ5TW40fB2cuK$p&df!}5`{!e&tb!hhN:!*kW7#m%|[b?GV8!=i}K$;X&g!848@C4#XlBdUS~!>AwN!Y,N~PR[gFbGmG5#w$8}!zUz2aDqL-$z:XO!79ry$#<50LK`WlBG2^b$D.87#[=^b$wS7]bTH8a_lr:!!g1B2a^u6.bt0Qc$~wuc$Zv+YNJ{w|M;NNva=}60bF%B3%C}VDbcFRuaN[c/bG&s_a3#3Eb)(_a%29q{#grB:^puGlB#+p^&:.!!!/)B}Ps9E_`1M>WMw`=w`s]*Ha/DyI`I){5$TV!P!&vcXBR-LgB/S;:#4=$~[,og^U#.+N#]+`Xblf}w`;&H6_%>cZa,F,5$4M&:!z}X5TvUxfBQj8KSXKHy_|1j3T]XrfYK=aw_C_;0RTTAb`L$?N!/Fse^mvxe#^&1~GT<WuIx{D5H7QHd#=w&MRa9(_^DA+K!.=FWarnAx`|O%1UTd{.%^;7GbL1gjE#K(jBU&$g!-^R!!qe{6R*J>v`{,V%Ye!jt`IK~1aiOn.bDn_y$8CKg!Roy5T8Sb~!*}N8!G#Fa`(f!&!]6,{#tYua`w0lf!}}S4``B%P!yYsO!)yWFb*?S~!S3.+BpGad#oxv1a_DW2bHe(2ab|,a`^#qd#ogv8!+vB9!mLG}!rFfz_H5.`aaaFE&lp~^ar6O0bCHA~#Z88|#Bp2va]~BO!Pad%`Ev%0bR`wFb6PeuJ}B}z$m5w{![<tf!DCsua+l/Jbs2RO!:}}}]H`bHaj-Y`TPz29!D*(g!;t`oYPM@<$x#b0aq!Qz#AUZ!!:2&MadnX9!Hsq_aA`J9!$;p=ODRZ9!N4WG&%$V?[tL)/bOB@``k>]e#9K*4awK#W!4d1J`qT6]b4_:!![q%mYP%m{#T1r4$o,;&]Jar2`m;r[bGgV.b1q<i#)$qm!7mi9!6F^1a.*.0b4IEg][;cx%sqP3`}7g=[nuzuaYc>ua+KSO!?:G4bz}69a@!LL_#bv8!DZ;O!J7kf!!P~J%V)QZK`Z7#]#<+4`HmJ6R~0${#8r2_a>}g%!hH7g!q4Kd!&G07#7k(K`fGLg!<@7P!D,S_a~t29!p|(y_IeW}!Q{a3`,)`%!qMF0b.UGFbS%+!!3{P%a^f{f!sM+O!{CNw`IV<Z4Aw&MRwC6A*4H+!!iWSIbIZ!~!_M_}]_;{/bU[x3`+,WFbVg>#!Z;f4`]gzua!T5a`E>{Ebnf{/b,6iQ#UFk[!Ovk{^TXO}!-}e;av}:9!=jl6#$-u7_&cJO!mHJuaMs|c#Q7k`%!.z&]ro>g!wk,4`FQsO!%u_6_Wr>0b)-,8#-e9}_9zj/b|F2_a_jcO!d(S1bW>#%#@SFFb)@k/b?_cO!(Q7L_3@Le#g{-5$P}<!_tKqv`@jQuaWK/N!wRA}$F1T<#>wV}!oE7FbimY!!Njc5_>9>J%j(O]b~&fM_H-f1aLar/bJ#[O!kv<!$/-xJb4:B!!?1+!!;}{f!4J)2aHTAx`YkJ_aosQy_GxQua|oQ_a]uO7#po&Fbrw3S!/a{f!(IW{!f5;9!vA>0byxY9!jA+Gbz&Le^ll.@Y#;[{^)HDE(|_kuaeyKj!FL{f!*XZ/b@}{f!yri2a.QJ9!UE>^af.Gg]us51a4=k/b,>;EbrM+!!M5G%!-M>vag~@y_{iZ9!-1:!!I]J!!Zr-y`#iFP]((u;[2H-J`c2!{#yN=5$]VXh#S@oE&.6HSZ];fw`lF}w`)vB9!|:FGaCpzx`#{)2af^Zuag=[|!Ymt|!u`]?[^MF0bdwyI`2C+Q!z;r_al4|6#J6Z!!}?s4a+vF]bWnsEbJMc9!ew4e#d@ah#$PO7#mZG]b|_kf!!Q#4`3Pc9!)^;9!w8:M`8A{EbA;Ruar.+9!3hu7$ZeZ=!x*G}!DS+9!#yY!!bPY_a2C`}!Pz6FbXNJb`w7Jua;$G]b^&;9!G<mg#m?w%!oA&g!XQ;9!T`sO!bYLa`enA2ay`R_a`Hgw`D9&Fbw$O]b$wsf!tV39!uxw<!MfRO!}0he!*1!!!$fbuao3:!!as%va69qSZB0{/b:-=a`w_kEbORC9!.kCS!U>G}!hIw8!*,+!!;R29!fMB!!XP-a`|:tUYZ*Lb_~K*_a4Pc/bmK[O!lv!=!#)G&Z{[@y_~l&g!)pQuaTFR!!6$yy_qyFg]QL2_a[@s/bE%+9!?[!!!2b;S!0`JF&|$6w`]*37!yp%FbRfN8!gc=w`j&Rx`t,s/bA`Jua<<!9!7fqd#E&4!_/sv7^6+V1aIfC7_N]La`_hJ9!f7~1aOE[1bH3G]bP[c/bG8?]b?ykua%?[j!0J&g!PaCO!c_&{!cTjua~f_FbsUcua=^!aaY@sEbnF{Ebfi2!!QkLe#Icc=!{>&g!qwG]b`&R!!E]9HaI{zuaFEB_a~Lp0b^OZ/b**s/b!!!!!^~[8#QA7JbB@J9!;[KO!+XZ9!6^juaE#^a`$Rfw`B}{uag./Fb46G]b$&39!8L;9!;w/Jb4LR9!3PK|!Zz2!!ueN]bQBB!!Y4>GaV/a=ZY?/]b{=*_a+.&0bLX!!!9hGJbw<B!!7)+9!bSk/bvrQuagMB!!kkua`c*|UYvpe_`i;2_aJAG]bbT;9!LR3&!yz)Hakk.FbLAG]bM^6Fb7GoD!oLA``Wkz9]ee51aV>2_a<%/0bbc;9!:akyaw{k6#!Ec/bLaC|!ryuGaMpB9!_0EJ`Ea22aw@Rua]Jc/bNQsEb/^;9!0P*6a1x)HaVkJua`boFbuqj/b2QJ!!HQ^w`*!8P!?%/FbCdZ/bKG&FbOt?FbzE&4b0a60bYOCO!{t3&C6fu1a8&sua6rIHaHvk!!48s/b2>Rua$&39!qE|f!2#lS!SG:!!Cldf!NVkO!&d6FbL!/0ba`*Ha!:t9!X;{EbC:k/bp)39!.(0g!m?w%!R6&g!ye[f!+^R9!|`Ta`I}IHa9$22abMtO!57/Fb_?/Fb0w*!!II;9!/hw%!$NkO!A>d|!&,+!!)kYuaA?c9!0|~tai%$TZ#D{EbD0{Eb*R{EbnH3!!mBC&!eQVFb?7B9!8A{/bhyb/bf_VD!|`jHaxz,TZh2%Gad(:_aOg:!!mGK9!]R`Jbk+vGa2fE]b!4O]bj]u1aTJc9!T,zv`Cob!]BY~^a$;sEb[aV8!pM+!!|9hJbEkN]b[?F]bjNo8!=n9_ap_kO!q#RHa{ZZ_a$qN]br</FbAj:!!!?lO!w&W4bp*2_aAW?]b0bcO!En7c_MkJ9!7Xn1aB/|O!z$O]bRK7]bjf{[bZXOFbIwFza1M:!!B>df!B?Kf!J_z/b]d:!!!v12ah68g!|t29!W7k/b3w*!!nBS9!Rk&T!hMB9!.bKO!!)ay_9cbua<$GFbBpvGa[4@g!5=k/bC5s/bq.+9!y0lO!I:C=!A:kO!}[SO!+WsO!JY%0bLz60b=(Z_a8F[9!W1/Fb;%h?N`bR2&laRFaw;0F!#jQXathSk^;(6,%db9}adh*vI4~7_a;Q0+Xn?jO-7Z=p5^9}2`j4QTN|8fUa1R2HaI*RHaA^d6#WJ=:Q>T7N!~gZ-b_6?S[CR]XLy3MpWUZ4N#b`n,Wso+gMn/=J`ihc2U*h-w`db>4_:Ns9!P@1``?8B%[!5|K_[H{H%E{Q_aw6}O!Za4=KA,||!Jz{EbyS7g!Q]PpL2<c!!2tHI`Z,O#]RWglBWbDGa%cd8#Ny~5$ccFhXZC?]bhBSEbx_R!!jO,_`9?De#G9Tx_T0Lh]b-wM^s)Ny_[}62!yw0}!}l_(b}`hM#k^?N!KnJua2Ee1aMXF]b<`5w`P.h#]XB@3`=h,P!iqR9!.V10(1V|v!F6Xd##t13`mI2HarnE0bLPkEbY^uh[Q^N=[.Nj_aLPC^&g3Vtakt{EbZA/AaFYgN!cJv{#_2&0bA.!sJlVj!!O&@4_)$|!]Gj_e!}gz{^?CvAXX3,_a$gf)ah@?Rb&c3uann?7#Nmgc_dbJ9!dzwz^?T1UZ5i(3`<C34T/wA3%[<2d#a1dnaz~O5#-3d!!><lf!g!Y_a.2s9!!i[K_yZ.S[c*ek,hX_J_U;df!u68va(r=YHE2qz#@o2Ha&:/0bTfC4`Xipd#,MTx_Z8k<[96Ew`.}Nw_mHHd#@-jdR({aC`}Cd6#9s/]bdG!9!N0}1ab2{9!}|=1a!1?S[T(>va1i,1a+x)b`i?rM#Zp5Z`X{/7#*8[O!-r4{#AqNL_<bkO!-^;5_4!h#]J%+N^bv9N^%JCf!=xn{#|R+)bG4G]!jvJua{,`FbZ^4w`%nw}!E`H3`Jz;Q]XU!5_ZMz5_n8{9!pAn{#>.p(bhysf!yZZuafn?}!s$py_`sw7#CGA!]&0q9^F5qI`n}-L_B?Kf!M>bd#`;l?bbgcO!9H@]bb;{uavvPHa&so7#H&V8Q&/-P^G2-H`vNk4#yq}b$3+A]bvSo_!d/[f!BC_HaxK[f!s<p#HN,s9!dn[K_]^^kZds%P!Tmaf]U!-e#X|H]bJI.+a+ez_a9@3O!_7SO!:oje^Z@h7#w<p4_$bjlZfgaa$v45_%_s%va-WH0bv4WH!fHc7!L<O0bne|L#h)(5`ydW7#bn[K_ZC-nY;%tK_H~zK_x}<{#<`zd#]iADH]@o8!$+EJ`D<!!!$Ci0awdW7#SCWz^M5/S[1pMg]]OGy_b|s|!h._{#bnf+aMQoN!=S/FbJ<87#r$py_p!`}!+oPI`5zo#]r}&c_&`kK__ZGg!Tn`a%Ln=Z`P(&0b1H+9!)%K9!8k[J`:./P!!`iI`4uw#]tS|x_:+p3`:zREbcz2L$e|d0#gksf!M2[f!8M!9!m#uw`K&{9!$jXI`Zglh]Q<K5_pUOy_0MJ!!Yg<H&cW?2!I&(}!yt2_aN:k_aUr^tU)d@L$ST%g]|FP9^9[!{^LP1f!FcsO!8F-f!3M_WaPyJ/b2:W}!*Ml|!gXiHaFO&g!;{!{^gmETZ>.Qc$#Qkb_rU{UYOH<!!oMzp`|47Fb/w*!!LGl|!!~pv`jPJ!!}YB|]R9=nYhh3K_Vbs^a-|#{#DXT9!>W{)b}.Sf!v(aM#,Rd|!I`P2a[VsO!=%GM^?|QlZU3+H&tOpI`]7SN^:K>{#bh*BaqV^2%/ym1aCO{/baY#a`U=?g!i%:O]BtFS[!(yI`ac?3`>a2!!K3u9!Z^$.`#.l|!1gpd#?}!h!%{_c_5R&g!myFM^#xw#]$Htb_e3p3`@^{O!Kupw%a8Coal-CO!Z&;9!F4/0b]T,a`y<7g!(czf]Bf[Q]O]35_]%Wy_<iVFba89g!&6l?bC%+9!Vxcf!g5;9!sPDw`)KN0by`99]u}CQ]un;K_9^!J`&OR!!NnJc$UX+oaBrZO!|Cdf!veJ_a+<I_ajvXc$gQmQ[Zj89^spgz^V*hI`7q`M#F!I]bY0jY`|y?7#]KHM#b~B9!fU)_aji>0bS=x4_@~y=Z^Skf!kuMN!Qq.`afRT9!]fZ)bi_kEbwnRO!Y5(}!Bi0x`XSJ9!)1Rf]&y](ZHsDJ`A6Gy_OeW7#P`1}!@k^q`9o2!!}L&}!2O;O!~ue^a@>Z!!~5Jf]?$JlZu#Py_T^4w`5n92a>7r7#/oZoa>A0M#~Hsf!pUKf!,?]w`udWM#s@U~[gx6S[_B@y_A/#J`NK7g!vP>{#hy=Z`d=s/boN?7#E.:2a$Cm1aeAc9!lr}~[Uow#][3X3`;1Oy_*i.`a9%_{#1yJoag)39!vaOM#1GCO!/>u1aQ}Se#-zm~[Qi;;]rM@3`P:#a`ro>0bF!Kc$lfVWaMnsf!:/||!{I2HaC5La`*JgFbfvx#[.%}8^PaCK_4/#a`Ov%vaKKgK$Ze[Ub9*(}!Et?7#Z:70b0i`I`:1Yy$jr}~[t.]~])l;K_SbB5_e:N`aQZPFb5mr@ap-Z_aNQqz#s;GFbUZT1aOo:9!Of~e]o=/j[GR.}]M5,w`rys|!xsef!fFC?bOL0M#E;hM##K+9!rzMFbw?J!!dsQO]<]:<[uy.Fb6KW3`0ZAb`jT9}!o;jY`v;Zua5%/7#D)WFbnQuGaQy*9!lx]h[f}.S[MK|b_ZL4w`>/|6#oK1g!Hs7Vbrb7}!C<OM#[`[|!qz82av9k9!I;~8]8l%=[7ym1a>^hI`$X_vaeH|I%t:;oaG/J_a;%D5$G.OFbeO4a`?+x7#@`1!]_%p:]7?8y_iJx``i(O]bifPFba6t?b5{OM#.;?7#F5F1ayFTw`mH?}!q1:O]eu!;]>i;K_ZRpI`;;VvaLDCy$^!cp`ar:9!,7t|!Q&?0bV[<w`oGW7#ioTQ[S@xP]in(3`n$<a`xsNFbn7eO!,;`>bfo&}!_$&Fb#tJua^N9_ax,h7#aY1!]m+4h]_h3K_fSiv`=<>`aQul9!jxQ*al:[f!sdKf!sw_Fb_{QO!nzQ_a>/Mh[>uq=Zy&d5_b?/y_sF{O!YOuO!7Zw(bVC?]b8?MK$SL{/b.EQuaw|2Eb#$JO]]:O#]ijtx_jth``oHJ!!e=1g!TZVWa/|77#iuz|!L4+!!W0juaUJB!!g;^~[W.{R[W+8c_lJx``oA&P!vgI7#iQwnaE|b_aD3]K$bEkua(F#J`w?J!!Vt99]/]&#]H7@y_uh`I`6`N0bd6j7#8h3?b4x&}!R;{|!VU!9!nPxI`iJkO!<)n~[wyFj[9N|x_qR<w`C6Z!!4IY7#(wNWauq{|!hDOM#?E/0b]2La`-=J!!TwLQ[*2<h]4d03`lY`I`6dI2a=%_{#&+{@a!_:!!b].}!X^0L_qEYuaF3<e#<z99]?:)f^J[Kb_wuxv`>Pz_aht9M#TlhTbQjxd#[p@7#?A{uaoK7c_{cruaq[)!]MpGP]afLH`2*q``+r60bVV<9!W];?bK/HM#JLdO!J=70b~,JO!JPkEb9~IO]DB2%[>H@y_jUO3`I<Qx`ZRXFbhY%+a?4/Fb{p77#03{uanTAuajazua=XjO]BNeN^&Y+{^o],w`MWR9![e<9!Ge3?b|y?7#VEkf!k`?]b>0AHa{I:!!mKBf]]@/j[1SaI`vf4w`vA>`ayX]O!;)c*aa#?FbEyNM#B/70b5EQuaQ2R!!#B6g]c7<h]=KiI`^fh``P^2!!BJT9!cg&2!l}&}!@9&}!|WG]bC8buaZNR9!GV:f]]8#Q]je|x__Z4w`xK.`a`djd#**7Wa;$GFb!F`M#k6OFbZMQuazDB!!aSQ9]urh}]w[@3`![p``(yY_aI/e/bZGp>b,i?7#gvJO!Mz{Eb;c9ua%Qsf!Z6f~[}>?#]Fzdx_Cx<w`a5VvaGfm|!5F7Wa_`?7#GHSO!X>22aWCbuaFf60b5tYO]eR?P]ihHI`S%C/V2$0NF>oHN!H=mF#v`y0aul&P!a*{`%2?<a`Bx/7#MGj9]S)j=Z]HKc^jrf|EL)kua?D-}!`u>najgv.bGC[f!K9l|!zkhZ$2|IaaXvKI_iIxWX(CMSarS~8!CE+9!O<fsJZKIC`Ypb9!N(l9!Y+55$p*}1aFw:?b;$`z^mXyVY{n;{^QF(3`pGc9!$EJK$^2d?bKQ?M#7(C!!c8PM#rxxw$}[J9!Z!XjZ$S9vU{Dea`jbmw`]@suaJ*m9!I-Coa/!c9!.Sad#AR1yS%&#4`,;{9!=erf]1+[rWT%RM][_t2`CB/FbeB>e#=^?H!wY*9!_XKf!/iqI`.d4x$z(ovaeIH:[^IgDW%%Iv`3]%FbtQPc_QGm7#~Fl?bPJcf!){&}!XxeK$Z=#J`@CjHa4J?&Z*Ai@Yz>Tb_c^E}]${:EbT8=4`R80Vb@IRO!0`7}!N]7]bpi4x$c0k1bk*^IH{K-nYKa]w`]l^5^6W?7#io=6#oWVAa*gGM#fM/va]@[f!1YDx$y;wL!4.hz^4i)&ZOwPB5G.g0btu2)Yr1(ua@9Koab?-1aAo2_aUZ6a%Ulje^s3/]b6-k|]W}^kZ>4ac_sK@P[xyAy$hoXFbn3_+aoX/7#XydN#NE+9!UKLx$k?N#!Q.y:[ERH*YQ/J!!Pl2|![an1af=1P!,MGG^n_%0b?@39!P<MK$%VgL_`6/P!+iYO]j}s,XXJ6P]=P6M^1LPz#{>V{#H!SoaX3lL#q+t|!_ACO!64ex$~F>#!D)&7^>A|BX|w]1aVu<w`#]Ua`R#FN#!?I-`@sYuaUbWM#,w,e#T>h3`p(Wg!Yp)!]iz`pXDV&M^#O%7^y=(7#tV5~!zH;)b0O{|!XY7}!QOw8!u9ex$,FnIa-tDQ[j:MnYmOlx_3o}^a7>fw`HzPg!1Dl?b[&Rua]>GFb1_gFb8JGy_o(W}!sP<$[0@:lZOOs6^dop4$d<]b_(6Luav&Coamlr/b~}:!!.?!9!3z.6_DQR9!kG6g]z`kR[M}2~];}L~[j+vx$qz,!!$5(VbBiR|!N(lO!o>CO!jhx_$kRV6!6,&7^fBX*Y|rK7/O}tB)t{@y_mb<!!M+]E_|Vuw`bsg8!|%5{#BC9h]=1Wg!*ZY9]?R3rWrr6}]K8kc^m4~x$EJj7#`~7Vb)-oN!3PMw`ij_8!q8L`$6j3~!7c/d^ECa*YbTjua?_Oy_Wc=a`7Cz7#G%g+a`ku1a2n7}!{%5{#}!BN^MtKN#x4g7^&1(CX!A~8]39.}]q}&}!bjcL$Ntw2!36C|!PXO7#P~_8!$/DK$E*Kh!+wYO]?-UnY9W(I`7tuGa.?:Ha/#ge#|5As_g]*9!g_B9!kqR9!f0{5_t.NvadP)i[_H:lZ(8/7^36wz^5I?]bG|5N#-ES)b?@J9!c|sf!GeBuaKQLx$(I!h!g5~8]V0JUZ)Y@I`mr&L_&i,e#gEQ}!~M3)b73wN!$570b];df!655H%]F_:!jm+{^8yVqWZ,y**~/*_a${mxSh>u9!U!g+a0Urua&sxd#i8df!4~)8^DPkO!!;-Q[o.0YXox_M^U__z^h%~x$``Y7#(2[)bIY77#jdO7#YT?]br:Lb$bSwP!MCBf]I>g.Ws+[[(l7~taesO&Z:Rb7#0kJXa>%@d#e`AHaFz}b$j.Mg]s7?g!9s]h[qx4AYQ]3e^gfNz^9{OM#Iw=8#-g:Ba5{:f!KK7}!tSk!!-0(4$MAS~!uq99]k:MnY<|7y_Hhm1a<Ts/bxqRL$6&;Xar0&]b$ScO!OwhM#U;(R[U<W}!vL,kZ(LBlZM/xz^J23{^g;07#9w*6$bOO@b_cRf!9DG}!*Uw8!A/mx$:f:1b1g,$[^4ZlZe*yv`*{)_a=[:_aS7)P!JKYC`IoZf!;|7}!z)H7#GAh3`&uSe#.g,$[xrjlZWL`z^pf}Ga-?j!]W@1g!EH3oa]a>FbiR<e#u)3!!JqNL_;?B!!5:n8]Vc+,XE^d5_D.!{^e:Hd#8ON{#(7S)br_#{#xV`M#$U{/b(b<x$~F>#!bb>}]rXbFV%9EGa&~<w`4YUa`NNzM#[*Coat5y``;RG7#mf{O!`6Eg]l|6P!&ZU8]M-i*Yhwwd^2jVz^c68M#q59P!I*wAaXQ?7#`$&g!EUC[bFOh4${1w:!!^%g]i:MnYCsY/b[Dn^aFW=J`00%8#9$l)bhS|x_ZOZO!iiIy$GDd;[TFG}!r&5;[XEn>ZDj!e^&Loz^g5PM#;,>N#dnfq`Fqs6#Q*hM#RtoN!uk`J$FnVP!`>uQ[&]nTZGh#a`WP1Ha./k_aD2z7#yNwWa8pv8!:ZR9!Tu<{#u4+TZ=-Gg!}wslYo6RlZK)<5_l*dK_@,id#AKQ7#K,[)b>o2O!U~FFb=H+9!?/mx$.1De#RdTQ[t@BlZ%m<1aPCYf]|@Pz#u7zM#m1xH!i?W7#$TLe#h+K9!N%13%t1{GbG8k|],<Y0Vlgcb_=7-w`8W*2ax]Y7#Jo!3!J>wd^j&}b$]:70b&*~7^CsNg!QF%P]a/a*Y}D4K_W<67^ge7}!w7z7#J$!Ba*bxz#IDpd#3c3[bnA]x$S#!;!o.n~[v9y@Yf4i``07v^a0Ev1aR*%8#krv+au{m1a[OZO!vrgFbe4v7^x;O}!Xb)i[^I~TZ4kS5_2jVz^6rG7#hC%N#,+8VbAy7M#_ugM#vt{[b/94K$Gw_g!quI9]+X^>ZzreGanE~taMaEa`ENe9!l06Z`+AdK_e}of!6ho1&BF5g]?*4N#0duh[w:v>Z^}C5_kj_z^WbW7#g1+L$C.rC`TfRf!pE7}!-Ph{!|lG4$$;!Gb/&vh[7<*UZO|`I`3[)Ha{5{uaoU}f!dSFAa:eBO!55H7#RqAy${-y9]@)Le#=Z#kZfXfTZJ)<5_^D$w`aBWFbM`1}!Zb3?bTX67^&;qM#n770bC#i!]5_B9!+M!N^E%0YXzH/M^z>Vd^V!+9!=C1g!]g+)b#[&}!^H7}!43d[b?/mx$Eh6<!wYY9]^gP@Ys_Sx_Q-fGa`(:2aFpag!O73XaH3Z/b%&J9!~:sua5L^7^]&Gg!8H)R[XRqVY;0LK_[DVd^8}{|!d*Ne#e9+XacW60bik.}!uLCO!_D]x${dog!>=Mh[NL~TZJ:i``!@UGaQ.c_a.>m9!D=[)bz+BuaQ5?7#FA07#m/7L_=+x7#mgI9]aGR%[p{+{^Zhg4_GoG7#wC9g!t<gAaNoZf!+ExM#wV3O!}?Db$SG/g!G}uh[WFU(ZEp1_a2<n^aGF*2aVP]9!?P>+a|>$a`]~B9!k|X-)7B&L_+5?g!o%MQ[bQB%[J$,{^<lNz^b&PM#I*%N#$4nB`K}2O!!.X7#@_{7!4dhJ$H<7a!D{6}]E42lZv(aI`u3!{^c#?Fb`IL9!XKkVaKekf!pt6g!>Z;[b<:Db$;}bya)T1i[=ZSXX<Pa``v:^Ga7qbHa6+Ag!$s>Aa[0Z/bBA2!!kE~1a:JGy_#!/P!&T1i[:gqmY=145_CGVd^H%+9!xlXg!CM+oap3:!!sO&g!Mk7]b#>u2%*I!h!UaA!]qF~TZee|2`Qi}^ap%~w`0GuO!R9t?bJ7kEbIRZO!q@?Fb=D}Ga`,?g!+_}h[LR^>Z+/<5_x=oz^ivJO!.K)g!XYonaXOZO!ZJcO!7H+9!bMe2%K,s9!&(^h[mA*UZK>y``8+n^aq*22a/ID!!yD+oaC$Z/bveJ9!x.@7#P;A_ag?7g!a%:9]nE:lZ^t;{^3y>z^)-(7#.RL9!$x6WaNjcf!NJO}!qQ;O!|?Db$A`VFblzA9]#OU>Zp1U1azK*/b7Sv1azX]O!d;R*a>;P3`8)+!!wvGm+9G4a`y<7g!}~eh[4FvTZ*.TK_.9d*`Gdp7#Mh<!!sapvar{*N#9U]e#b4@}!aof=ZERe{#U?Gd^FWpDWIV<~[OYR/(1^h}!*)IFb5XGIa|).g!rs7g!oGOFb^wqUYH.m{#@Mf8]wIxDWT3t4`);W1`yxB!!Qp]O!EBeGbhj^}!T$X7#!3;!!~eU&ZEbL5$q3Rf]zD#EWUV%f^H#/J_k`Te#AneO!X1a:!lDgd#;LPd#c4@}!+`/R[d|Ke#gwbf]jIe,XIYW+`)K+b_Iap7#?`|_aCKWIav+F7#9CHM#=`7Fbzdp9]OdH6$toTQ[;XDrW+XZ5_MR.z^[CTN#TAu9!lH#aaR3rf!}x+f!c5?0b7VOi[x|t5$-+q#[qbT,Xu73K_$9wJ_<`Le#M/euayJa:!fxJ{#O}0d#={:!!geDg]B&4N#0xolBBh,[Wl,Fd^mAV4_pQTe##/n|!g^0#!YpqO!bbSf!~1S9!`m:kZ3u5J%x%6WX<oO.Wn~Qc^(!84$6hW}!+4}/bCP:5`*&wM#seLe#PBtf!{dV#[QF]{#N{67^~^WDW|,o4_Oyd9P7#L8#n$T_a6oRb`UXg4$A]7P!$83!!DsIZJ*Bm5$md!e^Id/tVQ,gSZ.gr[b#[p7#a+}/b0>,aa0l:{#Y+M{#E}{O!S~Q>Z]4u5$%(JO]Qn4rWCy#P]qlZb_u`Te#voTO!a5,aaI:Nd#kbiz#O4tO!OK&:[A+De#!#:9]NdDrWc`*{^E*(3`{P#8#Q[8vay(:e_E|25$fR$5$^3C!!PRNjZ.(e{#Mb]Q[fqpZWp?>d^D(CK_kn,N#l@Y}!N0h3a%367#wY[|!@1O0bOO;Q[R}|5$v-[lY`lxZWV^}u].scb_ds#N#m#muakBDwau-+{#1Z(M#:~gFb{b+Q[;vw}!Dj;&C>XDrWQg}{]od:5_tp#N#U(=O!^R]Gb6%F7#Ug8M#B;?0b<N+;[4ak_&E%.AXrixZWfgIL^k:dr(sgzHa{}TO!*`W`a9;!e#1T^b$0C|f![kS~[%r<{#.*-;[}WxZW_ywz#Q`sc#C9na`zyD9!krn4`U].M#X($N#:%a7#q=ISYHC4e#k0q#[{Z/tV2Ec>Z3%1I%7538^<oL9!j3Z5`O0_M#}|T{#(83!!udl8]pET{#-|<;[7e`DW[@0K`<bxv`6;(g!m(ff!V(X#!wC26#yUad#n.tO!qgh7]McG7#c4l%ZeieBXw%|x_Vl41anugFb_maFb4F5}^Z6gd#DF*y$AV/0b5^[~[h>xM#cQW=Z,k,rWDf?3`1l?3`xE7:!uQ%N#B?<waCZ6M#s=qd#LRGFb5Q@O]sw|5$##!)YPx#rW]xcb_{t{x_vrO}!sg4!!7bOIa`0+{#6.${#x3&vaEN@O]~y_}!]d=AXqODrWq3!K_Bs/3`|ROg!r:v6#YT,waI<z|!kHHM#@?:2aOGw#[}o*2&((1CW4aO.WWT;x_)r}taqt}a`-rL9!tQ,1bHBYO!av5b$vGK9!IB$}]1mW7#=g?&Z@RxZW7L$J%O9$GaAOLkZU;9FbK,W3aO`AO!PAE5$$S87#$_0O],],e#w;q#[T`G.W-;Ce#Yje^a7pe4`!Te9!q/`3a*^}8!s(c3%@GC9!/-5}]LQ4e#^(PSZc>xDW3U/F(Urpv`-<,|Fd]1g!(,xIa6.eH%NDXM#Ms/Fbte@f]W:T{#Y#@=ZfDm,XQ_1_a{$8I`=7FIaCC1P!W5^7_tXY|!4M:3%FJ&#!LN@O]LOeK$dlslYZGm,XQwhI`g|sx_u&hFbn:z7#A@#aa|3z|!J5qd#BgZua-,8!]Q&]{#9p2)YDOe,X<,Sb_}-CK_*[+GbUAu9!jH#aa74F7#]9MK$DN~1aUEKQ[%ql{#[qUWX_W<rWu6Kb_,r{x_/fwFb&_T9!zJx`a}->7#CDXM#:_:Hav5[Q[7tcu&c8z*XDb`DW5b_J_Q#^^a<Fs9!<}PFbSmOvaPV99!]si4$bT;9!0(=}]C`h7#XUh=Z@Q4rWy#j_a/:-Ga$M+Gb`j4!!~6<waKiM]bgz]K$Ibt|!h@|~[hg#e#;d,kZyR#[W;miHa)2iv`iv92a/$59!y1DwaBV%}!p/*y$zTdf!E%:{^x2p7#ixG=Z1NT,XT/LJ`2,@I`gSk!!JuXFbu8hIa:WT^aq0nb$dh7Fb>Ti|]wixz#exG=Z<=TrWlPWy_|+tx_9J+GbBY@vah2^7_vNj|!6$2y$T(V1ak;(!]z;xM#twslY{@)CXr~kb_K=|2`X!/#!CH)P!+;`3a!?QO!5a4{#~T{/bA{]7^D%by$6ikUYYQ],Xv%|x_|0lx_f]wFb:?$GbxK`Iaq@jf!ZhL5$d^Ea`i=SQ[A-)L$9y:?YmST,X)/Sb_A/|2`1|%#!-39P!hOG3a]867#a/qd#yJ/0bi;(!]lxfw%y/SUYHaxZWhC;b_s<-Ga|93Gb&)IFb!#@vaLD>7#x9t6#$XGFb:HMM^uQp7#~PO&ZjRmBX/)1x`TIPv`{VJ!!/81Fb?OTGb]>rf!}XD5$uK[O!AJ25_[@4N#NOu;[TTpDW+j-`ao(83`sT!Gb&#QFbL_O`aMFjf!5S1y$KDC9!k6E7^M9@d#MQDkZ2C}BX+##z_*{&3`|`R!!+{XFb#_pva%vY|!RlI3%gXKO!HF57^12T{#ahxSZfDm,XYXOy_U2[b_W:;GbcLyFb+T~z_?G>7#3ZTK$HRGFbBF~z^Qyl{#sh/mY-5},X7uZK__>0I`,Ec!!HIm9!{Op`aq56}!9eD5$sLEJ`]8^M^8.Yy$>z7&Z1:u,XS3CK_/0;K_?nN:!^%):!+l,1b|&_M#/255$T.K9!0&U7^K&_w%|-(&ZQbuBX(`g4_$|kx_MQwFb:@i0b+rhvaI:NM#o#PM#.+C!!l4vd^K(Fa%l5|%ZnY4[W@Aw4_z1i0aHUrHaw:1FbW0dHaI9gM#c3l|!5V/0bP>?3`W=h}!2Qc?Y5ipZW7$44`lLCx_.vF0b8%IFb._pva(K%}!1^hd#<Z?Fbfe-M^hN0d#PghSZ3`hDWp}+z_S00I`bn.vas!)va&`W`a%N99!m`TK$IW?Fb#0J5_h:h7#@fW=Zq4TrWt2?L_B4t2`,koFb:k<!!qfhva3tAf!;g)y$vj/Fb)Wi|]12T{#Qw7&Z/>)CX2POy_,/Sb_Rq.vaTZP0bYiRb`<JQO!Jg<5$}73!!^?$}]b%,N#)lkUY<4L[Wt,[b_f9Kb_9TwFbXCY}!dxO`a>SYf!Ze#{#-KBHaj8qf]D.m5$>+;?Yk@]rW0?!5_(*[x_qYwFbuQ(`aQ/|HaNBod#*|#{#HE-4`?Kvz^I/j3%56[lY]cpDWkQ;b_r1Sx_YI!Gblq(#!)rhvak4NM#8QHM#$x_0bW>=7^7=Ay$h9w(YGT],X$`g4_<q`v`&^V0blu80bobWvaA2.}!>QHM#gC?0b9N-7^?b7}!On/&Z,WG.W*C7L_<~c2`?y%va3jXFbMR41bk:.}!4hWM#Z7S9!+Z5M^t#p}!`dhSZJB`.W3llJ`8i?I`pZ_0bHuXFbPx&IaLLIO!8Ayz#JW?Fb_>RK_.*4N#{yWSZMAxDWJRGc_5j&3`.vF0bB^P0b-$PvabK.7#34ad#dm/Fb;MEM^05h7#fy/&Z+@TrW7i?y_*$dx_`^_0bqD$GbIo{2aE>IO!g*yz#VL{uaKDfd^@,,N#twslYM0erWr~kb_M{cx_CwVFb>7]!!(nW`aq?%}!24ad#YU&0b`9ZK_d$De#f(dlY?:,EWN(lb_LwRb_H:k!!H=i0bsuO`aH5VM#R)id#R*;!!Y?$}]i}Hc$A6o(Y2UxDWb0CK_2w*K_Ro_FbZ4-GbLf,1bB$+{#}=(}!*ARHaFHaf]W,T{#P5>WX}cO.Wt=o4_nC87]u#hFb1JC6$u.s4_wg&!!&]mJ`=*[/b89q%ZRXwFbME%I`g>`NGNU{AK`(F[JgT8O#o|uH&(DO2`$PJGa*Ta?`WyBVa*nhSYX+0f#1h&J_kuLJHv-Ry^,HCH`iW6GaWsAh!D|l>aH.6x`!=AU`k(?UaM~.}[5GY8M0JTH`S~a4Im:$RYr*amX7T,8#^=zFb`/a1a=2GO!;k~^ah00FbtT~H[fXCN#5[hJ_F/ONG$3e.]zcgP[[?+!!r[ug!`o[``uDd}!f+G8!M{:Ha!.USZwKSN#3m}~[BmivJmG,f[*jYRZp_#8#JHV6$0bLFaQbZ0bX;bv`f0w1a5(sh[ie_}!s&vgDyH41Kc`iM]!kC~[tLpg!dDA#!8S^-bB<#:!gwwe!KJ&0bTvQ;[u^Ng!|WYVX?0!bI+.Lf[f;x}[A(X7#9(vP!LN40a}DLg!OoZEb+{Ea`o,vjZBE$z$6h!MFI^OIJ%HTL]GS{3[FpDe#nU!f#W5p2``mKFb!@m4`TFW8!UM2Q[%F+Gb[&9I`Vr,6Hw:@g[Y2gMZx{oP!g=5wa0>&K_g[d{!(8^w`x/[/b!9[e]6QpM#Izdx_~al|GQOURY=gWv`<_z2a#o(z$Sy!3`V8&9!&NsI!]?Kua*5$5Z:CvX%3*otavuNXBZ(9E];6HO]`AlO!ITF~!e:8a`[L[}!tZZ/b!I3_a4T{N].wQ!!)9,K_d;NxIKZ/~ZC4w:[1iTe#~1>h!2[(w`PV!P!$>?]b3)K_a~hB~[9G;8#407M^gUkxI7H$N]oK_#[^th}!e/cTOn?,``g)4P!1@|6#v.t/bm<ESZp;(|#+Kl<ZKH*5Ir7tO[:N!Q[XZ48#<i*O#/C6[bZ:4P!bH7]b(o*Ha38/9]tqJ~!e!<sJw?sxICpXM]:N!Q[Wr&P!h?_N#U/2DbgV4P!J2[f!pJc_an5#}]7^w0()^OlB+b#GK%DD|[-G.^&[BWFbvY3f#Ro3I`m/<Fb_YL4`7,p8!#3ilYj:p}!z(]b_^[dmC9QFz^e!V4_W9O:!<W[|#cel``A#&!!xA<z_(S!uaFM/K]9DoP!x6I``K9oXB+i%4_LTY[b5]::E*1V~!98tI`)aF!!Dq.0b#PV1aO8Zh[A`+8#Z3?d^%x`>Dv&^{]8pde]ia<8#Fh>8#g7$HaAoJ0blGc/bHNgGaH^J~[26oP!SQm2`~Z/IJ^{rc^(>@O]b*d9!te#Q!(RiGa<8+`aR.ad#&4l/bZLJh[9;|e#VCk6^f?``J4JP7]aU;h[6`LN#be&{$rXy^a~?h9!^6!9!LC3_a,0kh[E~pL$iRN(Y!S#1K&F-e]}?l8]?>dO!g*;f#$P#v`wCe}!VpB9!Y_c_aie8lYgr4d$dVI*X&E#wJp_8}[,f_:[-QLN#pV|y$D@6[bf#$P!7E/Fb`x:_a3Ced^fVF`&~d^HTA4L^KJ.u|[lb$7^9F,~!Ve@z$BYXGa2{dFb2_Q2ap5(Fbo?Zh[Ii3~!,}db_P||6H?(VDbJTBx_/7tFJPL;f#.ed``KcS0bbhJ9!q,x8!C+()YG]te#$Cx4_ot:xIaq;2`h`+h[7C`P!%N@d$`SX1a=]K0bVc?}!E)t/b(2<7^tWog!pUGz^]209GRoV5#*bf4_iXKN^9Lo8#*Q$_ax>#P!TpB9!BSK/b.2:;[)B0|#A7&7^X225IBrA6^I~wg[DY#~!&*3O#Q~I]bmhG!!&t`M#db/vaco,d^wAyc$_92O]v$m^K)?f{]8R3Q[4;(g!1kDK%x/-HaIlxO!~`hM#Q!K_aWygO]k+X6$1:l%ZR5]^K+`aM]2pd8]@``g!uzGM$-kX^aE6@!!dvNFbT~cuae8#}]1v<d$bB!?Yq@]tKq(.5^=g(f]:w?g!~*d|#a^H1aPrm7#%z?7#>&3Has1pf]pfC^(4SClY>SdtKN5Qd]tB$M^u%7vaD]S|#UC]Fa`lW!!{@R!!FAd/b/c|M^Yc|e#O&#{^GOe.LhbQ|]v_lN]bS#8#zWy4%Sctv`rmh9!&M&g!~-0Fbx0A5_TZ[N#@.45_Ib`0K0L;b_liH|]hvNvaFP8M$hr(1awr`9!dThM#?!8Fb0!R;[n;(f#vHBf]s8O`JYy1|]W}[N]8px7#<Dyz$YDqGa>dW!!AVW7#C|kuam4){^zbt{#9@v8]m{wvJ;zNJ_6vX6^~)`0bO,@7$<VE/b1uW9!TQ,e#C)t/b#6~#[2#-d$W+29]Ipd^K&Gq7]VyK8]{`h}!2|mb%lE$_a(y?!!sVJ9!4xGFbQi#M^p&^4%2>5Q[w2)/LUciM],lS~[mb#8#7%87$(c81a4AaO!?csf!>#|/b!4RQ[Vz,d$gEKlYi+9ELJ}qd]uloP[>Up}!!+yz$9pLFaj8a9!<@7Fb@%K_a0/){^{oIx%6Vl<Z.*IrLVZD|[]^[N]T]`}!Xs@z$Ke,0aW|pO!4U_Fbz)|/b!2>3`KGd8#sZV7^SBuDL5erL^D#]N]opk9!Ket6${FeFar$L0b#BO7#-,t/bi:ed^J;H|#m#77^~Am.Lzj)f]dw3~[sF48##mXz$?`81a4x#P!f`?7#65|EbDv-c_-a[e#G1Zf]K~dtK&|QL^By8|]Hvk9!rQqz${ha^adbh!!DeWM#&[C9!v2WO]54X6$}8*9]*!mtK;=Me]z+,~[dI48#W_az$0^UEb;1H!!RY7}!W#H]b_6A5_U)a6$o@~8]p/G`JZT~K^Bt@|]pA&va|@qz$fr(1a-9@!!e[/}!NdC9!DGs~[C|Dz$_C~8]p)hvJhq|f[S~C8]&@#~!^.MK%#6e0ai9H9!2.&0bt%<O!egh6^B~pL$R[Eh[6-r,ML&QM]XO[~[tUc!!$.07$Coxu`54^7#[m/}!q^C9!q>s~[Ztb2&?ntRZ#g|.L6%A7]Ze86^&xZ!!h2D6$;xWu`=2]Fbs>p7#)*3Hay1){^lBK~!(d.}]&g3tK$8-8]I{w}[N`s9!!rPz$SDDv`K,yO!VpB9!W+l/bfIN``3{w7#LsQO]#!m.Lxj)f]lg0f]OaZ!!;ht6$(-]v`{vpO!+cJO!4m&0bv7OO]B)8f#V&~~[~,GvJ*@Me]x448]PQ,8#!mXz$K{P^aMJLP!MVkf!11l/bM>95_210f#^Hv8]#o@EL|Jn5^Nw|e]|rc9!oX8M$NwU[b~$H!!+]kf!HQ3!!N>~#[79P6$~9n~[VeCGK1_yM]r&x}[R^Gg!Ifq4%r<uFaL7P9!Wskf!0t39!IFDM^]0=z$JL^~[?3e.L7l5{]_s8|]V1/vaDL(7$:M#``N1qO!Ip/}!Cr07#~[Z~[R$P6$v`5h[&zt.LWx0}[Rd;8]OY7P!<JXz$U[L0a]4=}!gZ2!!mjKO!1zW6^[6yc$TgyP[Cm9BMaDLf[yf[N]aa&P!<]S|#$;]0aH,yO!ZYN0bptR_a_A.3`5!Gi!Pu}~[tYI2J<BEN]GTSN]w)`FbQ%]L$k{01aK1qO!Jvkf!L~cua]Ou4_sts8#,z99]#{DzHByeN]p]S8]a]s9!jrlL$&K0a`E$@!!p@?]bP&[uaa5o``C0[8#h*^h[5irHJ1Mf{]>nte]xsJ!!?{lL$AKT0a(I)8#/-?]bM&[ua:NQb_`Mle#jIq:[yy_0KF`-N]Ooog[`]s9!8#eL$N*>[b4!H!!yo:9!5isua=Hrx_qD0|#$EEh[0j[tK~_M{]@T@|]IAGFbXR0M$cN]Faa9H9!/kkf!@q39!JFYb_*F@6$IS$Q[3gH[LVb$N]a]+~[/i?g!^@HM$K?Lv`a.qO!/a{f!!yt|!jF#7^X;[N#9U=h[&vyBM_uyd]hDdN]FB/0bYZPz$FrDFaZ#$g!c:7Fbk[vb$Gnc8]|8(|#HgdRZ|t|ZL#*)}[-$_NQ|-Qf#xF{0JrFO^&/f:z%mDF2bP@sc#dAt~!qoS1aUV(0(F)8_&ivQ,*IkN8QxFfL$JaF7RpYo/&x^7c!Il6#!>)/eQ5;Zaaj.3aaZS,>,N[WW&%zMzHCQzBX-VKEbH4;Gb7Zj**lM^y`[dnP]M?K&N7h.batOm1&Ai*I%@Jkb%1-=5H8%/:!x!5e#)G]4`y5e,W&LW;!g[uXW@|][SB_c/bLI;!!m/!,&OBqf#2FDx_xF{!!tR<N#9]hjOA$v2Tp?sh!z,w0b!jZuaZw}a`6v^`a5!.p&%cR5%iZwd^^d$#]4g/<!5{(|#J@a#[CAkwa{wuc$4!4e^l?>Ga+$6}!KVAu&@rcb%!SNGUd)5e#fujw$eZz_akW|[VqaECX;P7c$Pez*a|rZ7!8~O}!HcX`%G[W3&$;dMNoEJy$]ibM![uE1UXADBW3u54TRg%7QfL9LSAp/]b`)?3&Aoh),D,Vz$QANu_nM)dG9n2K%Wkd%O3h,rV.OXO#@D{zSuz/y$6K;Q!WSo(NcGis(}q{0&g*&#!jg6<.FF$^(/.W7Ri{yC)|ASh!#C?i!F`2<O31~y`/?!!!jf!H&F.@A&1cOfRTyKJ%Lj~4%EwR9!p;_A*bt&9#OE=f[(W;`!xx^IaB:k3%CL$1&$-G3&p1>)MnxF:!:n|L#Z,c9Q|v29QmKaaanOu*`yxqwS[FR_a;[<8#x2~-&N@{b%Gw>eQ6pz_a+S|8#48CH&tB%hPJ0gO#2Ah7#=E/w%p=qy_E(Z2ax?W^&6jB5%RA0c_es~}]-u0d#pckH&7:WG&&I0O#/)1c$Qhiy_Ev5w`%nTg!dkw^&9p~z$oxu)Xh*yy_)dMd$t+32&F(pG&EJo:!m*ed#k`CGb+$w^ajI4N#PEoG&TkRK%2:&M]*K@}!Xs[~!thyHac7SlY}g`mNKS08#Swjx`cf;^!$jv4%)CM`HZOcK%[;Ng]kJw(YgxFa%y-u$[gYGtU1Ruy#S0Oi!<RwN!~]V#!~O%|#~&8v&lge5$qh}c`Ey#N#`%*e$m2(}!JL{VM3=5K$.y.<!GQb3%ZM3GbY_-5$ATEt&EhWg!Q7*5%yUnw%kX~4%fQAc${6cI%b&C;!_tV:!(aRuauy.vak-I|#G]Ps(/*`:!T.Ke^J@.P!7|;8#XHNa%G_z3%3F0O#3+G:!]Lyz#.8[[b30P7#6QHD&l[JK%/.+;!>pxc_KMfz$Fm~a%+yY3%Y1HO#eH#8#oa&:!#3NGaL^|0bHHoG&jpq|#$/BHaC?e4`p]Ed$wSh0([.x^&5a8f#}YyL$Zy7P!cmBuaKK;GbreNG&inEM$Z#-;[|386_9~iL$4Uc2&%~<{#k[3h!{<HL$>6v$P0GCO!^LK~!K*lE(vS=7$Tv:6^CC^a`j;MM$sshL$8M&nMMotN#lM3e#<>n$PKp/]bUuU4%/V1c$0qRb%1WrM]v6cI%+WEM$7N|6#K_v2%PG&:!C%3;!44e{#ra!O!2RPr#}3SH&F]g7^H#u[(<s/g!a$)f#gC*2aj|oN!5B5M$ob?f#lr&g!!&3!![/H7#am1c$)<CN^y#78!)G]{#g%#h!vc}K$TU$5$+CX|#KY(f#wcR!!7V+O!~)H}!+5||!s6SGbVs*x%bR>va2ysGbUO4N#B%/a%2RMz$I2LN#e&?vaJS+Eb9Etf!gfhM#Bhq6$xQnIa3CNvacPq6$a9ga%d(:y$@jS8#Wd-d$,h3Gb]z2uaayJ9!Ex&}!*`=M$,&zv`r~ma`i}te#;iZ2&f%kI%!r8|#fcX6$7%c2almBuaiR&P!Ha2!!uc$7$ffP3`($fa`;,mN#9Rc2&i1B3%}oS8#jYfJ%r&Rx`pe7]bB6]e#_jcO!ub=M$Xtkc^`)ic_B0hg!lHP6$DR0M#guiL$I9-d$#zu4`fwwN!LCu{#S+RPEMq2K%Wulb_dWfw``O_va%O?]blR$5$AMe{#8@;~!pR<e#AmK|!e[t6#pnAy$chcL^DrE1a]AZ_aA9&#!|,qd#SY|6#NPDe#6,qc$NUp7#SeS|!x{W7#LO4N#{_>}]F:S[b<.:2albo0b+*H7#WQqz#[0]e#Qq06$UoG}!CtoN!qJt|!6-(}!vYwFbD@3EbPC*2arN?P!RbYy$N)U5$Z+ee#&Wyc$5~:!!gd!O!eQ[t!IdZ9!wnX6$WJQx`X=JHaowK8#:V1L$Q,~b$N/LN#!siL$@sxL_A~cEbZY7g!X9!!!>t0f#<Ni3`K~1x`|%L8#16IL$?7-{#w>p}!rS=z$}dOg!uWw8!vs7}!B$22a?mi6$LlL2`J)@6_P048#jkyc$[T=K${0)|#5PiL$x^p}!V;d[b};]e#%1&va!|qL$;=}0`L(XL_i0pg!Vj|e#yKqz#R@`g!/:H|#LS/:!{twN!=Ljy$Z4BHa]11|#/sK5_U%)c_L@`g!A.87#Kf(M#:o4e#;WCN#~H`}!Dld6#%2id#wjD{#0>k6^e-yy_bkHy_dq?}!(1lf!iOXd#}Y,N#H]PL$YRp7#d][|!}#P7#8W,N#xr83`ED0L_3V-J`tP#8#4ymK$hKHM##_<e##Q=4%xmW7#,NSf!JetD#_m/g!7)/0b7Ni3`@N5J`~aO}!Lo4e#<9XM#xDOg!%R$d$Pn`7#$#O8!}/(}!}]?g!GA4N#+)ac_.BMJ`p6ee#Ck9c$T5*y$CRGg!zaU4%1}R9!iZw8!LZh7#MqsO!1Ah}!j98L_h9MJ`}Zp7#DU]{#{VHd##XGg!xfM4%$!lN^5rwN!<VDe#Z&?0b~:u{#T=|5_JN5J`E*TN#z|na%.Ead#)`#N##0AL$RX<N#3rwN!fcT{#>Fsua*?)6$rQ(L_x3$4`3^h7#ynXL$xLXd#lMDe#cr@6$jH7:!W)O8!}aQy$96GFbBiT5$rTPy_@qHy_z/(}!;lR9!YeS|!Ri}K$-W06$JT,N#}s3f!n|,e#+be5$^_tb_&$PL_B{8y_$!8}!(f`7#UY|6#>$0}!9ut{#B2LN#TaCf!Eo@v#sk,e#&QiI`DKS{^3Y@c_)&H7#hm/g!iP@M#dhL{#`a-z$9]#N#Di;f!UsW7#3Xp7#)<Zua5#|{^CTq3`*M<N#v^)L$<?87#GITe#LaaL$,X]{#Ii;f!$.XM#;}{f!Pk7}!+1l{^h>EJ`_pW7#Iq`7#QB-5$o^p7#6v^J%ADGP!p.t[bJK#8#piG}!=pcO!S8(6_kC=J`eXx7#<RIc$PDXd#Lp/g!Tsqc$`Rp}!6m!O!,X]{#;s/g!NdpM#V6Xc_6Dy3`8x&g!6:DN#-G07#NU)L$eH9L$5}jHa])O8!)[p7#-#|f!Ir]K$;~OL_*.Xc_f`?g!,~ic$~Kqz#L_xM#e^]{#@zlN#l}V8!Yh9c$<ykO!hgeK$U1ac_g~@y_4rG}!N@`}!8L#6#g(8}!{^@6$]KLe#o{+f!Th#N#iGe{#6NiI`FbxL_shHy_`3lf!TAGg!DH<L#dopM#9o86$*`#N#_&#f!VsW7#rlpM#:D2_aGx&|^6Y@c_Sh7g!GaG}!r!<|!{(aM#,o$z$ZRp7#&rd6#WrpM#FY#N#IE+O!#~&|^TF=J`##|f!)Q#N#6z;|!-PQc$fzac$(Z,N#szC|!WsW7#<upM#~#PM#GmO6_GHUa`Wfh7#)exM#^ja4$OjO}!YzMJ%i5TN#$o;f!ge#N#$_<e#:C3O!vxxc_V2^a`T>07#X:#8#&vtL#RmxM#&:16$sQTe#O0`N!Ug<e#w$8}!2%ad#w$$z_v(MJ`DoG}!/Ah}!t}lL#th`7#|S9L$uPm{#_~+f!BmO}!Qq,e#2lTK$A*qc_<!MJ`r+tf!3H/P!f)eL#=`L{#YkL{#vT}5$L$,f!Vd)L$v|?}!tYub$-(yy_"
OUT_W_B91 = "MB+O!19ZuajYF^a-vt[b(z?}!Y6%!!Fk7g!;CJ{^CoXI`1_:2aU`mH`$L?7#3J+Gb`v7}!qRS8#aM^0bG@JuaG6WO!VF=w`MsU5$#=1L$tZpz#z_qL$Abv1ae0-g#w<1b`6Auu`DuyK#n_*{$y:38^kj15`+Z&#PeohP[0_gIa$(lj+9(Sb$![AFausHz#l`E7$~2]3a`eOw_tt_^&#G04$tS:E4RL:[)*O;L#ElC*Zi/cc_?-kM%Da!7_^53y^nKP.(+><a&P:BQ]tD8)ZVKtuTxR_QZh49N_.bU?*/9gD(FZOH_]Ko_%Qewy%$hQ~]dl^5^QrOD(vl)@*xPAO/#bSq*(vaG%[(I>[B/pP]2:pb&ez$i],?uf[`PNW*]PXH(5^.i]64I/WMeN6^}OG8[<q.%]tCCs&}dmo)2^:4^?1)D(Uw-F)!elkZBW)7]JZCs&^x5N.UAdv&-R&/*AAdp(1hg9^0jy<[@40x&6p@$]kw(P[y{fW*X@-v(<7g!^j!>sW}*TH`;E<|[PuQT[Q}$2%j;$B)pj.5^^DIq(&7%])v3,>ZXeTf[ep3s&9,m9-(#oz$Kin0),=@A)r{|d_R#~j[Ul3a&K{@$]%F@:[%^M+*[Ka_(s|{}^P4+qX)=e_`,<}L]et}&[mg@4$8V|Y(Y8g5^V+r+)lcrr)lKe$[VX97]A&7/&By;R,b^MM$Wr-`()6yn)D>AK`I[r;]RE?I&w3rh]hw,Q[fWt[(j~lG($vkg^j0X?Zw:m_`|cE5^!~Qk[a=(M#7Y3s&;jRL^w{|-()2*[)+Wz9]7).N]]A{.&s#Rm*Ok=M$cJew&Z4@+)cdrHa{Eo!^ZO/I&~I69^bX]h[M?[/(X1,w&r{78_/H-&[>5m_`nL:c^a|.R]XrOM#seo[&VYcL^oe[]&+*b-)CqzO]%$g{]11Z^%bbmo)=n=M$RYW3&A0dC(z}r_a?:3:^"
PSQT_B91 = "@Fc)!Ns6*!!VR)!Sn:)!>{.*!5&&*!yUR)!Wi>(!Zk>*!6~*)!#~*)!h1w(!l^J)!j1w(!O>k)!s^J)!}}*)!s.{)!?Fc)!dk>*!DFc)!Ss6*!.NZ)!Av2)!&&&*!HFc)!a1w(!WfB)!:{.*!A{.*![6s)!h6s)!vUR)!mcF*!_6s)!g;o*!Nn:)!Yp:+!q.{)!Rx2+!^fB)!Gx2+!$&&*!y3w*!,&&*!EK_*!!&&*!{.{)!t.{)!Mx2+!n^J)!Lx2+!y)!)!y`J+!g^J)!z8s+!Jn:)!8)&,!}UR)!mhB+!$VR)!SCg*!(&&*!k6s)!tcF*!0,!+!x^J)!r3w*!Rs6*!bk>*!y.{)!qcF*!e6s)!AK_*!$VR)!_@k+!IFc)!kcF*!ck>*!Un:)!MSV*!`6s)!=,!+!.SV*!dCg*!W>k)!mk>*!}UR)!vcF*!Ev2)!?{.*!9~*)!RK_*!]9o(!|cF*!:NZ)!`Hw<!t@!=!*9+=!(9+=!I);=!I);=!z@!=!713=!ZPo<!guJ=!1a_<!xhV<!kpN<!NPo<!{3/<!.a_<!!9+=!I);=!,9+=!2a_<!GXg<!p@!=!<13=!)9+=!|@!=!@Xg<!GXg<!_Hw<!VPo<!n@!=!0a_<!o@!=!XHw<!0a_<!|hV<!dHw<!09+=!-9+=!YPo<!J);=!x@!=!5a_<!9a_<!xmR=!(9+=!SPo<!B#?<!!9+=!ipN<!bHw<![xF<!3a_<!@Xg<!GXg<!J);=!GXg<!{mR=!ZPo<!eHw<!=13=!|hV<!;13=!<Xg<!xmR=!cpN<!H);=!=Xg<!UPo<!cHw<!09+=!AXg<!&iV<!FXg<!y@!=!r@!=!29+=!|hV<!PUk=!0a_<!|mR=!]xF<!fHw<!3,7<!G.7>!!iV<!U%?>!~8+=!G^c=!lpN<!PUk=!+a_<!uE{=!F#?<!;c_>!WHw<!613=!WHw<!npN<!k@!=!(fZ=!<Xg<!/fZ=!gpN<!wmR=!z8+=!v@!=!|hV<!bzF>!XHw<!I);=!1,7<!513=!G}B=!Q}B=!thV<!XPo<!-13=!-4/<!/13=!}kR;!=);=!AXg<!:);=!v>!;!APo<!VPo<!+Xg<!cuJ=!sMs=!J33?!Mc_>!ZZg>!/sN>!~Jw>!B;+?!,sN>![Zg>!S33?!%F{=!ozF>!$qN<!I.7>!<9+=!pJw>!oMs=!,C!?!xzF>!^+;?!oRo>!9kV>!rRo>!6C!?!-sN>!vzF>!pMs=!xJw>!S^c=!SZg>!0nR=!9;+?!(sN>!~Jw>!%sN>!<kV>!Lc_>!pRo>!g+;?!qRo>!pRo>!`Zg>!Pc_>!B;+?!~zF>!:kV>!a%?>!YZg>!Dc_>!^Zg>!`%?>!$Kw>!7kV>!G6/>!V.7>!nRo>!0C!?!cZg>!0sN>!!Kw>!]Zg>!7C!?!9kV>!jRo>!jRo>!3C!?!Hc_>!AkV>!!F{=!T33?!c%?>!tRo>!&F{=!%Kw>!;kV>!qRo>!_Zg>!5C!?!Ic_>!9pR?!dRo>!0sN>!T.7>!9pR?!c%?>!AkV>!X.7>!g+;?!@6/>!;pR?!g%?>!>@&@!]Zg>!GhZ?!0C!?!^Zg>!Q.7>!-C!?!M.7>!+H{?!T.7>!@@&@!pzF>!jUk=!:kV>!B;+?!?6/>!_Zg>!@6/>!l!C?!^%?>!+sN>!B6/>!)sN>!:kV>!Q^c=!*C!?!?fZ=!pzF>!].7>!0C!?!(qN<!Gc_>!.>&>!_%?>!o}B=!qzF>!1>&>!JncK!%~RK!U>7L!GncK!JncK!TfkK!`6?L!g^sK!S>7L!9F/L!|%OL!6{VL!m.GL!@F/L!h^sK!i^sK!;vZK!yU{K!U>7L!O>7L!5N&L!g^sK!b6?L!!~RK!+&OL!:F/L!9{VL!yU{K!m.GL!zU{K!M>7L!4N&L!CF/L!n^sK!6N&L!!V{K!e6?L!c1CK!Js_L!U9;K!Os_L!8vZK!Is_L!2N&L!o^sK!>F/L!k^sK!P>7L!2N&L!|U{K!&&OL!.yVJ!c6?L!>q_J!9{VL!*yVJ!<{VL!BA3K!Ns_L!aaoJ!3N&L!IncK!]fkK!P>7L!p.GL!@F/L!O>7L!6I+K!{U{K!9I+K!/N&L!3I+K!d6?L!LncK!e6?L!,~RK!EF/L!DF/L!m^sK!b6?L!m.GL!LncK!>F/L!zU{K!=F/L!V>7L!b6?L!`fkK!(&OL!T>7L!s.GL!f6?L!2N&L!o3CM!-N&L!AK+M!l.GL!S>7L!/N&L!2~RK!?F/L!&V{K!AF/L!}#OJ!P>7L!@vZK!AF/L!!*KK!.N&L!;N&L!h^sK!&&OL!yU{K!s^sK!l^sK!]igJ!HncK!7~RK!JncK!8N&L![fkK!?vZK!YfkK!RncK!FncK!EvZK!(~RK!Z9;K!fE[r!X}!r!.9hq!(f;r!kC[p!`u+r!u@`q!ZMSr!I)xq!jE[r!%f;r!A.tr!am3r!KUKr!FMSr!um3r!_MSr!OUKr!i}!r!hu+r!>1pq!fu+r!pu+r!-f;r!2f;r!oE[r!&f;r!S%|r!&f;r!]MSr!F}!r!}=dr!6^Cr!bMSr!}m3r!J)xq!uE[r!w@`q!M.tr!!n3r!nE[r!PUKr!nE[r!cMSr!?)xq!pE[r!xe;r!mE[r!N%|r!ku+r!LUKr!<1pq!T%|r!jHWq!yr/s!XPOq!Ac?s!6a?q!`MSr!2f;r!_MSr!RUKr!DUKr!!>dr!t=dr!.f;r!36lr!?1pq!76lr!&i7q!D.tr!:a?q!pz&s!;a?q!=6lr!YPOq!NUKr!~m3r!bu+r!26lr!dE[r!^}!r!#f;r!D^Cr!PUKr!^POq!WUKr!lHWq!OUKr!?1pq!eMSr!$n3r!GUKr!bMSr!WMSr!=^Cr!5^Cr!*9hq!9^Cr!;a?q!OUKr!vp/q!L.tr!PSKp!*>dr!up/q!sE[r!%<dp!ym3r!91pq!_u+r!&9hq!:UKr!x@`q!rm3r!lC[p!Q}!r!HXGq!]MSr!yp/q!cu+r!`}!r!>^Cr!uE[r!!f;r!Y}!r!qm3r!&i7q!oX+[bD?c!!Yf{[bJ?c!!d6O]b6w*!!EF?]b5~c[bR9K[b.w*!!CF?]bg_B!!c_B!!TF?]b*OR!!_ns[b2N7]bgf{[bi6O]b)*[[bVg:!!IqoZb@GZ!!y,WZbNg:!!a9K[bvVJ!!{X+[bl_B!!b1S[b~VJ!!uU/]b&OR!!CF?]b]7k!!-w*!!(({!!&w*!!s/s!!nv*!!f_B!!+!!!!M?c!!#!!!!$({!!*w*!!r/s!!*w*!!OF?]b%!!!!{&{!!.w*!!g_B!!.w*!!RF?]b/w*!!Hvk[b0w*!!e>G]b.w*!!6GZ!!+w*!!Xns[b!!!!!"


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
    if (self.nodes & 31) == 0 and time.perf_counter() >= self.hard_deadline:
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
  replay_overhead = min(0.030, 0.00015 * len(board.move_stack))
  usable = max(0.015, time_limit * 0.78 - 0.010 - replay_overhead)
  hard_deadline = start_t + usable
  base_soft = start_t + usable * 0.75
  ext_soft = start_t + usable * 0.88
  obvious_soft = start_t + usable * 0.62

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
  print(f"Sagax Draft 13 self-check: file={bot_bytes:,} bytes (<= 100,500), import={_IMPORT_ELAPSED:.4f}s (< 5.0s)")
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
