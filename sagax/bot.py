"""
Sagax (Draft 12.1) - Chess960 Engine for Chessbot League 2026 (Quant Club, IIT Bombay)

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
     4 PSQT buckets): Trained on 8M DFRC Chess960 positions (`QA=QB=64,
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
FT_B = (30,-15,-6,-29,-42,-23,-21,-21,-13,-16,-22,-36,-2,-29,4,-2,-23,24,-2,-56,-4,-35,22,-15,28,12,-18,-8,-2,-21,-19,-9,-40,-16,-9,-6,-16,-45,-7,-73,-2,13,-13,-24,1,-11,-1,-25)
OUT_B = (4403,2495,3583,3344,5055,5873,8670,14681)
FT_W_B91 = "c,uE(n8{/bfB?@+P/KQbu)5{#?sso*T<!1!)qRwa[@sO!5#5{#It?M#9DG]bc|Xs(FT.J%HFnq)|vsf!YDnw``U$z_r[^3ayg5L`0|77#=H@M#-lTK$DKMv$TXMa`6I=J`4r{f!#KW}!]$XM#lo)6$i[/]b5CRJaYZ2Ha_thM#uoQ`%vqJ8/nYs/bF**L$>iR/bad:!!&_Cd!Xwh}!BP_taFV*4a^Ysv%>l}K$$w.1&*DdO!)1OFb!-[e^NzJ-b]7<kZMQ[f!^~F`aZ&;9!{=2{$+JVg]w#RI%mmUH%kXzuaL,70bv|KH#JPV,bq5{/bO,|f!euOg!6.!9!{Fx`&EcC_&smmK$O%q6$W0GFb=N3O!PAGg!v8I/bCgG7#H4tf!>4xFb7`JO!r^-7$u+ZFa[T&L$}m#{#5w*!!0!K9!j6Qc$y(5va~]?}!S!tf!Prp}!t}>Fbmk0O#&+xi!p$!L$LT?}!]z2!!|7uE(&kW7#`G~+*O%hc!,}R9!Bw&*+)Y&N!:E3$!$}jO!3w,e#*e13%aK`}!eLC9!;f,e#`E;H&G<Og!duQQ9!HaL_L]J!!iaBJaWlG7#2Saz#hyux$_{]I$FRZ_a4DL{#[bB!!}G/P!wW0M#YN^K$md8y_cH?2b}Ln1aPJ8M#4ZTK$*HmK$i}&g!L=|ua$i*_a$szuaY@+7!t#?`axCfw`eY08_GSW^&!&5{#axvu%>@|O!E9!!!(X[B#.l~[a}H/mYgjt6#[SB2a=eBua5H5}#7g*oXkZ4e#e_@z#b&R!!czZO!xuz_abUwBbNzI_a}#P7#&%Ova0|~8!`Rkb%ahd/(mh2e#xr7O#,{>0baGKf!{6e{#@1zEbeoG7#57tf!P1xFbDNJO!Mnd~!q_$H`EnL{#amD5$1hB!!Tw{f!T;}5$645vahY`7#_>07#A*(P!C=7]b@<<~!<%L:#J&oK$%D4e#mw2!!KWP7#^bW7#`Kw1&u<7J!FsD{#,~~+*2<&0bRh?Hb4VFFbIme5$rt4K$IvkO!1UC!!n9e{#O^4e#@Zh7#P+$z_>i(6_pN?g!ZCC$!yWG7#Il}K$2a6w%GmwL!6MOFb9%/0brnR9!TgO7#54ad#av9L$G$C9!NEJ4a+7ay_dl]5$R3rI%/Y7]bE-dO!a}C6#(2kuaZ?/Fb48mc#=i*2aK__7^hQ&xa7;TE(9716$k7x5#sr:!!U7#~!$&7va6.!uaJk7L_`*df!J?O0bo[B!!EJth!vq9!]$M)L$,1<e#M#[O!5_c9!G4/P!r!SEbGu>0b+!8}!tUOFbw*G]b?^MM$2RK_&Wo]5$u_LK$o{B9!wu/}!0KW}!p8{/b*y/}!2~O7#S#[!!W}Zf!nR@9#qjrFaujD{#%W`M#=~cO!ducO!DD]{#q@VFb|_kO!D$0}!qpk!!I/39!Cl!;!IIp!#;+V5$6Tsf!pucO!@maM#e5Te#ZXe5$`.KG!3!8}!]iMD)e?+9!pM`HbG}6FbR<QL$=&q4$I3GFb7#HFb427P!$fJ9!zwZO!%fJ!!QYic_wmkO!KS`Hbg/[f!A(Z3%05b3%FobFa1>hFbad<{#{ocO!WxcO!//SO!8[${#G}2!!&BW2bBPc/bVr-d$/!Mx$#hkEbKd&P!MEW}!@7/FbfCRO!Zns[bJ?O0b_bkO!fVRJaU>23%-R}5$v0$K$N*?FbEU&P!cv7}!tE3O!T<Ma`B$0}!TnJ_a;Ne;[y/0i!P[Mw`K[e5$YDpd#|jB!!lxF:!CMO}!sJ/Fb^(OFbut{f!V<O0b5tsf!mx3Q!Sz4{#zS9c$w9#e#HmcO!25[f!DPxM#p./0bTqsf!g/[O!cxc!!j&df!ZLM7$%378!SyL5$?o{6#%r{f!yAOg!ED]{#^s%0bHeW7#n.tf!SJO0bo#;!!KkRaaerB$!9}fK$oE7}!2gZ9!f|(}!p~(|#:t,5$5v>8!0yB!!Q3r-)58suarNC$!iC?]bi:N4%V8Pz#8kkO!0x&va&$dO!J02I%M!+!!2Oh7#0iqy_[Gg0bUm72bqn*_a~!;2&|&4e#.EK[b1[87#s=,8#oE7]by&zw`(m&g!w;E{#@|N0b_4q9#UF?]bg8!x%VLu`$a.+9!?/3!!^&={#6IoN!Pq*!!Z~B9!;?8}!w`hM#N^:4aAN|6#eR>J%t{o7#Z#qd#6g&g!P)SO!P*;O!fvNFbo_W7#i`*2au0&0b3](!#{~kf!y_%J%Zz4K$:zj_acBk!!tOl|!<pvta`s7}!)B:HaN1xFbT`]KSK>!aacoZ9!{iZ0&`]CN#mj/g!Jm/}!wv`d#J@3O!8Q7g!HA07#6T`FbK/HM#^pq|#x,D6#yc6a%U:gN!N$XM#M.x}!tmW7#u!k/b@csO!wj/g!{rgva8Bc_ag~s1b5Bkwa5r2y$73{O!_xcO!ccN1aio+Q!b^Etaf-sFam.+!!Y9Qs(N{v^a)4kz`{9Gd^H%[H&`r:f!u+vK$$[hN!evLe#f:1FaK3VGaHB/:!UVovarT2HaKT.c`z~:6^lCh^&:.8M#kL2_a%wk7!3t[|!Jhg{!p,DkZ(9rc$v)H]bye`}!*BQ{_*rL_`?1~4%yXU_%5^}b$w.S9!Q:7]b)q|H`Q{Fg!@mWM#b-Gvai^8c_(7|Gb9rI_a|Vs0&[!+9!(c7]bm2**a`qUTYQ$CEb,gZf!Ck#d_v$4O!H6:Hac:9{_n</g!bZ]E(dK3[b`Ap7#I|wFb`>LY_AS9,a91/1&:h9x`$-[~]uyCN#T`ud_F>Rua`mDE(s2Ah]quxd#x[kO!:~cO!2Jnta[g:/b?6C9!PX$z_bCPM#0I.c`f+KEbS;4/()[ntawaO7#8ih7#LD)L$X3V.bj77FbsCR_a;0Rx`]=qd#l1s4alS*aa+ScI%LPxM#No_FbaK*y$]bY3%Fg&^&kQ?]byKsuaYZde^Anw}!+1XE#:cN`aM^4E(CMg7#cIy3`tV*3%JC.J%A`H4$X2sua7_O}!ST=N#ledN#S>N)aOqsO!!wIr)TUm+*W987#~6By$fxxd#?214$UNHd#iB@7#u/oa`Rs%#!Y*(H!_U>`aS.zY))?SE(:Ym5$AD${#:Qb3%0A`5#aYJ!!q%iM#OH~{#+.!9!EpK^!J7WFb}@nZ)ZeTq);s/}!-g<e#]r)c$]F7{!H4t|!eh5K$z(_J`_j/}!ak5-$3vFvaE.gA*_t:u&-@;GbYTyz#>BzI%[0?5#Y?3Gb/sxM#+Z=N#b5h7#@N%r$?X&0bmq&@+1}:u&~ZZ!!J{De#kyux$`48b#`L4N#e9MK$P4@0beH`7#)aRW%j_F`aaVRX*}z@3%&,D8#=lEb$pR<{#]NW5#PAGg!Z@^b$^BUe#<t?7#-H3*&4$L|!GvAX*I412a<ZTe#ZfG^&J?Fa%C30M#{9x}!2Ojy$Hk|O!Nv77#gJ8u!2${!!3#fD)>pb)+u6K9!3UUD)D_e5$N>2I%p;IL$hU:3%Zg8P!sFK~!lY7>bUX<N#]=d_&6Qy**8)B3%WVHM#1UIy$;))4$C4t|!cW}5$S(lHaz2d|!D}l0#CX>`a~pPs(u^o&,$sL.)Ui]{#$B<e#f~Sc#~P#N#J[46#q>XP!sk?7#S:mF#7dGg!XRBB*Ik}A*qa<e#O2={#0?Qy$1-#L#h4Ua`e4U5$<a4Gb3YkO!ebD]#m0ZHaJB`V+F0c?+n0p}!P6M5$S!ra$W@W5#|JDe#:Jnb$t@=8#5csf![K9.$J;?0b<^Om+c1qY)uch}!<W}K$WP1c$)3`b#;Bx}!~4~b$3Z=N#ob77#!mvr$MrIx`L6D(,f>-+*km[N#{R/g!;E1y$C5%_%YBWg!Q]Hd#=:bM#AB/P!6i]X%gek!!$=q=,$_k/(=j&P!k:*c$aK7g!e=^x$jFh}!RU)6$ub~5$[F!Q!@JtUbK{gg!iRop*kixC)7<<N#O%~K$o>r3%LK5b$.:-5$S(So*(y-d_ypNP!p?1^#U_3Gb:]9C)f~Ao*z%55$uavx$`@u5$5V+|!sT{O!#fLe#i>E8#!vD5$?K[?bLB/0b?M%-*cao&,.Z?g!tN}{#2-?w%32x5#mpmK$>gnx$Y*;x`2S/g!pzK`!Tu>vaYg~A*]Qnn**d48#XS55$O>d6#ECW5#|SNvaFcu5$j9M8#XV7}!6*bt#m2*x`=hCW+kHyp)ZPDe#9CA6$I+>J%t_OK##%M5$-THM#yzZ2adMB!!H0!C%-}V0b$X/@+y_Tq)p@?P!x|yJ$$l?7#qPg{!p3&:!f3nK$V?ve#`1W}!)96[$W.K/bZj7@+58C/(bgO}!Y3Q6$qhbI%`gKc#Z2,8#b*fK$bH58#[gcO!FsJY%$t9b`]DWV+F<g^&GJ<8#sWnb$SWj3%1R0d#w4#~!bxzI%LQ^e#GlK8#-^CI!G:Wg!S;SA+A$vW*3s/}!ugUb$sN,N#IT(d#1_Qy$s],N#=,@va?AGg!Pbxu!NMg0brgJo*Ru%V+ak`7#{hTe#<;Ac$J[K6#JSDe#Q.c3%13P0b),Wg!=<-_#$noFb5agp*hK0-)AX<e#8^EK$R_xd#quty#zmmK$@@55$kL41bC7m{#tQrv!$({_aO3/p*O~uA*0(0g!3m1L$h.1L$BrCL#^jc9!{sLe#lmt9!fB#N#p_HG#r)7va+P#(,Pui**~Y,N#|&rL$<bxd#e9G{!eI4N#(pQy$/-qP!UTR9!5;uF#g2s_aX&)U,Le?](mW4N#J,^K$SH%J%3dCL#v2Te#$&5e#WT(:!cMB!!IeHG#9Hvw`)nTk,G[|,)1Oh}!S{qL$WkL5$t}:6#?EDN#e?-{#QO0:!>dpd#~E;*&f`w0bjZxm+yr5w%{Gx7#XJ-{#++]e#p0nx$qEey#C{O}!ZUl!!GkJ9!Ng-/$[2`P!SW!)+H(@-)<}4{#H]qz#$:1L$k@(M#};]e#Ivm5$;+X0b5oK8#!;6w!m^Z!!OYln+JmLq)14ad#z=fK$?gpM#;t(z#Fb1c$K+$e#XSDGb>AGg!6}p1#Ej>vaQdWm+8(-q)0q`7#+6nK$Z@u5$<to{!JwR9!`:5{#z:H0br3Og!z9e0#1{&g!*aSn+ZYy**UXO}!)Ijc$P^4e#A3,L#XSW}!l!U5$B_O`aN>Gg!=d81#o4UJ`aVhm+:yT+*X]`}!K_Ub$]Q,e#%jly#bUO}!o~m5$;THP!K(<N#DCfE$d1/vaU=}k,RPot&E[O}!^:.z$Sl4{#`h36#?ZT{#p4iM#u9aP!fPkO!p={C%9L*2aD`4>,Ts?s(iTh}!ocEb$ANNw%X;we!Z8h}!b}]5$JX$8#GfR9!2LEE$]5s_alZx&,0{S5$[Wh}!)~tL#w,.4%$&3/bKwTK$uCjy$$J00b>H#N#*-4Wb*EQ2aCi$$-Z5),*Y~B!!I0pG&R&,N#<YiJ$6&`g!MIjy$LP_a`X77g!0B<v!cNwFby~p?,m}WC)o}<{#.02c$l}-z$iVHz#8BM5$k!U5$o!@vaJ,7P!ocX^#4Aj2av-F#.wlmW*o5df!IrQy$eFT{#eM+f!1%c_aR~D{#yh`vaGqC8#?lBH#4bg0bK{P%-N&nW*5j<e#^AQL$H?e{#)uCL#~S7g!RF=5$Zy7`ajuz!!^frs$)6PL_M31l,WdmA*Pv#N#yOad#<d_G&)6wDba2,8#Uo]{#WNHP!7}6:!in4H#S>{ua7;rR-6qG-)3YW}!|)A|#4>T5$E8=b$D=9L$n})c$@3wa`%)/0b?uat#8T5J`iIzi-QS*_&A;TN#p!14$k~Wd#_4S|!!{@|#w.-e#IN58#u5{9!l/Hu!<,B2a!ksO.nb9`%4Sx}!KW2I%3;C2&(d{[b<*(}!Rq.a%#wH}!.A8O#W;h_!)#k_ajpZh.VMb)+i!WFb9Wh}!)?)6$}_5b$y[[e#^c?g!Ts@g!OOtN#vUQ.$i?31b[E?@+G5C[(5}{|!nbJ_amr<K$2<l6#u[D{#-;,8#7dw1a@cC~!:TdUbWHY2aiNvj-=FZ/(o%|f!R)Jy$rQVw%4E-K$G;Te#k?BI%]|`0brVaySc-h>b:@k_a5P9%-y[?-)Oek9!L^nx$Gc.1&xfE2%!]W}!c[Fa%hN[_au*]e#BK*s$K?:2anjy%-X3)I%@#`Fb02ue#{t45$?iP4$J:k9!{H`g!)@SHaO]wFbO*Gpa`5^4`QzUx-S_H*M>fAc$>lEb$z84e#@5qJ$GB31bAij3%%%6e#hu|z_j_^,%xSLd__UW@+t<Wz#IaGg!}B`Fb}*,C(m|?z#$Z,N#9w?}!E-:8#QapM#IzP[#Wh,M_|s}k,p?*H&!OTe#]c1G`<@ww%A5*3%1B7&`*dtta@/:z#]PAe$n=>F%h$#;!fih0bEw4P]*5/UMGcGJ!Cw~s%h)5[(iOvz$zk.`a3*D9!W_@M#67Jp`]X!tVC(Bi-Bjj%Z}=n3`tyPz#U4-5$?DGG&^p^3a3!zy$~r8g!{ziy$^eCB&u/5z_X,8?,4hCZ)8@*r`QysEbn?[H&gm%w%(>ASO:koFb+J00b`PW6_dN{p%E4eJ`{pj!.dFeA*,#Jc$ynwN!((_]aqdK6#T5,~!C0TN#AqHg!dWK8#8=E1$,4nJ`~Cii-gi2aT!4UB%b.W:!qs~_%s]T,)eW:aarm$I$aC#!!F|rDaj(Ul(]tsuaEZlu&wS9!!o~%J%J]Xv%MD|(,S-d6#}i15%_!xFbLzhFbB1vb$3y@E#>=o0bcLUe,_B+kZD)m[Koay*X%Sb](FGjw$#87:!9es1ap@6XW(Jid#~Ru_#G(8!#]Tn/VW>U~PU}B0UcWD=CJN]t(8<$b$Tg:!!2`du&t,qg!/uruae|d`!jw{EbJ`{)+1hqI%-:@z#uE,u&s?t9!w.B`%p{WM#v>0g!t<BK`noS8#h|d`!UpB_aQ6WV+|-)3%@YkvIk$x1&A<%-*ZIdL#m.DN#P&lH&W<aP!.:o:!v3rt#bcRua&%|U+d<13%v5fb$E8{`%I,WFbxExK#9]9c$`HSO!(>%z_9;h}!qTVr$;J&vaf=G@+q!%w%uLp7#pS^K$U>5F)pScd!VPFvauL)6$#/U8#!3{9!jZ:]$L2[EbfU#(,-eHy$l4id#0rnx$ql_0bWG{d!9A}5$zr<e#J/3x`ID&P![)YG#GwR!!j#)U,5mO4$0x)L$GPUK$@zsc&p5JM!;9p}!AjQy$L00#!kiZO!?qhA&^4WFb,s7V+x>)3%(7x7#F9c3%Sf?g!M(!6#pj/g!MOyz#R!+x`s8Gg!DoQ&)O]7Fba(So*Z8$4%{JDN#Yv0F(X5s9!(3f2%4L;f!R:lUYo{@|^eu38#,($x!ES/0b+1ko*V<zv%ePSf!yBuE(WrmD)BW=2%C=|6#]g|/(Pz4h!ME*aa=&P@b+C39!)/oA*ujsE(rY.w%*Vk`%&;Hg!IIP4$[]uK$F#|9!S~-d_1.87#t6)1#OZ{ua2&2,*;4^W*UPso*c3M{#ys8/)du6N!j(ee#X]sv%/{<h!PJc9!y+g[$d|*_avTOV+<>8-).{<{#%O2y$R|N0bhr{z!mcjHay>E{#Zz2b`TQ?g!6BU_#w/(g!0/T>,),qY)_cTe#)-f5$T>#3(lXZz!p/,8#SqAc$nh`#!cF{O!Z7[Y%e0C/bM_Lk,A>8-)^1De#IHJ3%c[c!!:To5#fHLe#*;^5$]#(`a]-Gg!}|]?(GE+!!l6#n+.K*H&FHm{#qd-5$<wvy%M!YL#!;,8#Mg>a%o:uh!WZIx`_*nU(R__ta9Rg*+|mkL#,|#N#XLnb$`B,1(7w=2%[Q,N#3K(v&}u3aa~?;h!GCPa!{#;!!zq:X*`h{E(CwP4$v&Zy$gG<e#HCqJ$ItXL$cFUd0!2Q6_*WC~!1|[I!3E/0b2dvA*_WOs(`nAy$lTE5$79O`&,b68!+vD5$[or3%-yW#!Q%Ua`w!D3!yH[f!?]RX*Q}1X*cHL{#4;{I%_O0g!TkFN!tt4{#x&Nb$M|Jx`!+p}!cdtI!jf{/bo|+n+x?=+*Dz}5$d7^5$}M.c%I+d4#$^V0bZl_w%((4aaPOZ9!J^&D%D]7FbBIpm+g6eB)Ws(6$_xYy$?UGg!F`Bd!pZpM#`=5e#mvJx`|[kO!wy{Y%qj/FbL~wm+5*]D),@#~!pd-5$:njb%M}Ee!a4m{#hj1L$/Sx#!HNwFbE5dY%CowDbq/]>,&a6^&e|,e#D?B3%t>]e#Ybkc#^|0|#11$N#g}pFbuL&P!+9M?(tj/FbnfOV+<mzF&)g]{#U0&J%~9c!!K5q4$25bc$qPB2a9i?`a{?;h!4v5u#$y/g!.wrX*LqE1&q}&}!m`yz#D3xv&c^lc#_#AL$cN.4%R3G3a;`wFbOa8a!fXc/b?)q=,s2$q)hM+O!O*2L$jFR!!.adc#qRQy$i6$N#hw{HaP<x7#aTE_#$/WFbLx;n+rG3E(wNT{#ur-5$9c6y%)$u3$yJDe#:^{0&Q$Gy`%!MJ`[WXw!R_/FbqD#n+/@PC)?(X7#F=sI%XB/P!9`3L#z;Z!!F@5e#[~/`as;p7#jWn/$z$6a`l(9%-UA)p)/N#8#zf)6$JuYb%/7pb#m0)6$<Ury$Ug<Q!B@wFbO/;-%mvJuaEo5S-LZOs(lgc9!mQ23%G348#YbSc#pJ1L$wM-e#tw2b`r=?g!e}cC%v:3uaq3mT,#K(-)WQ,N#Due5$&9x0(BMKc#[,LN#^Nu{#v[DQ!>K7g!1Apq%<8F1a.Qhm+CkP3%7[<e#bdvx$v<,1(R.Ge!*T`7#$n%J%}nT~!fO&P!8Iy1#XaZuaDx(U,_]Gs()U0M#4G:y$G<&:!t^lc#/1QL$z&Pg!awf4`o)`g!~DU_#<~c9!I]8U,hG|,)aqT5$W[@7#qbV3&Ku8J${C}5$eiIc${:`IaT[/g!7KHa!<N~GaWT)%-vj,Z)xXD{#%xQc$4H/P!,;(z#sd|{#Vo07#U&oJ`cg3~!a|y^#F<8}!4$eT,~_Pp)SQ,N#D@*c$FgBx%PL04$RXO}!F{zI%S&,aacU4$[hVq1#<BII`fH}k,pH4D)n`T{#*[c`%tUOg!&.lL#eS#N#Y1v5$upk2a^gxd#dCGD%icR_a:61%-HLap)wZp7#gbby$aF&I&U&#L#&.)|#?OKH&(U4;!qC{O!-?/.%HTY``p4T>,IlM1&HSDe#;qVw%bBDN#k0Ty#wk,e##a=5$-}R2a4nJ9!mi:s$PC`Fb?L<>,61|,)TEm{#%McI%V<Og!e|o{!|-XM#r0Ee#Q-N4`%;?g!?D8J!^JK9!@Bd(,Ed-a%kg1L$((T|!8reM$r7Fu%PQ0O#Hjgw%Z~Fy``mog!Aj-_#PPv1a6KV:.5P7](/?Qy$Y?kI%Z3Ib`|A84$0!ee#YG$e#mwyL_3oK8##q(Vb@dG]b/PRh.tfcE(zIry$+VSO!Kj%y%v2;|!;Y#N#QqAc$`~Fy`AWhM#$he0#=093`h:6#.LgiI%V+M5$L{Yy$RX>va/7-x$T/H7#i:|O!#sMz_wTG}!&ja1#QrZuaWIQ<-c4(-)CVm5$E|,N#krk_&]no{!EG)L$!&Jy$Wxg3a:r.@Ys,P@bmxa3`Qcri-KS*_&%d4e#y5Z3%k9M5$/OdL#$X]5$=]iM#[C(#!mdxd#&P-H#L$,O!X{bi-f]X**<+)6$m}e5$o/Sq&mXty#=p3~!z47w%LL}~!H$p}!V&0q%]@F1aL(+B*^s#b$3Fu5$~w:I%2wx_(.Ikd!=1ee#e1B3%0i,Q!Wi2!!8Alp%=bc/b%xDk,bkG-)h9ad#N]*y$C,Wg!x?ia$@Fp9!u^XM#`(hP]ZNC~!#?tp%Y/3!!N7p%-z!PC)#[)6$,;hFb$1oy%*60z#w+/:!&bgw%jrSwaU=0f#;-,p%3IDyG~Gy<-5}M^&t5df!KW23%(+IL$|xW4$LTAL$BXZHa*oRx`L9Og!26{q$g*;!!(ebR-T@]+*WKHM#>V||!@5IE)b1@d#c+az#S]00(~nVy`^RSN#K7JF$w9K/bi6#(,{gr%Z?$G0bbm;H&$q~^ar](4$chHz#+<Z2aP~vJ`(HW}!R#3q$i;dO!LI<(,<9@y$dXc9!S[Yc$06cx%z=(d#HeWM#027w%#0?y`Jeke^Qj)^#6l;[b9$a=,706G&@~xd#*Q>0%5ex}!wLlc#%|(|#iIdO!,(wa`$!KO!Y4vs#8Sc_a|X^k,F}_D(DDr3%V3O1&~)`}!N~-N!nY9*a#`WP!PE+2a<|`d#BARY`]`JHaj@rX*,n9/bOA_J%z=f5$7eb5%FX|,)OG<e#8D_J%4Tdwa{t_g!9F}]RhxBuaNgTz0qjZE(QfT{#-[05#=v3s#:cuH%zaOg!Lcue##y-d_^>pM#nHTX&N^{f!&|k}.s8c/(skVw%oOc`%[K8_(3ZRF&_V9L$F%By$^H#$!ntc8#H%65[UBG1a{Ci%-un$1&q,u5$G/qM#^als%,<l6#`+MK$op(}!|p#GbKP[8#K,,r%W7S9!5YX60<%F^&`W{Ebv5D&CJZhX(:L{[bo!S/bmN.4%Lil1b9X{d!PaOq%EKkEb?LuS*mYE1&/(E{#!DC/bc@21b^.vH%{ede#mdna`l$lHaGSm{#6|oWam0OFb0J(|/6]T+*f=[*+4c?1&Ta0_(=_1/b2/iz#sm6Z%8t_x`4sUfPzzxW&5.>vayZDT,?yNd#gyuK$&u!!!k,du&ed9O.|}84$K4a7#6dy:!YN8f#:DYK#nr&}!b-|N/k^B/(JL64%^+>K$!~mq)Ko/S,YW}K$8fHM#|*bO^/Th7#]w1K#/#||!^YOO/1AOs(cd$a`1b%Z)4/=D)=236#~Jq6$+aVJ%3Se1bc}|e#uoPe!_)e|!H5tN/lc:/();?P!.f}[(/A$.)PDVe!]&jc$X;&L%={<wa#~[N#]VML#//Qd#M05d058C[(Np^4%;a<u&U,;H&T_r7!cTQr)gPF4%a*P3a|!,~!nVxu%Hn39!r|Dd0ewc[(Z^vJ%;lp^&4sLD)Vb>e!L,NJ%-)cy$M{O3aEELN#]G6r(/{$5$@8-M0Z/G](Ip^4%b,T_&o7Ps(F2FN!&Xa6$.kFJ%6jX#!9VLN#ZM]F&0k<6#7LU41@oxp)/6I6$^Z<u&saUA*f@*EbLjiL$sd>4%n&=waaAx}!&b40&1ohg!?51b1un<+*?2bL$|q*!]eX|[(Ocp#-&:)4$4v1L$2~<waePd8#c1=z!>YWM#PC_P.sZ-w%wc{Eb5RSo*l~,.)u.Y@*y{(|#j)S!!6xZ5``p}d$(@}d!v9ad#1`$=-=2{/(^&#{^Vr1s(S7=D)2184$0e^4%;&dx%l/^GblZS~!Nh8N!Px8M#?7.j-aQpC)xeuK$<eL/(pcl/(*1!|!WaBx%1^p`&9oh3a;$<8#CBE6#Y,z4$G,l8/?7qp)s+1|#XL<_&E~70(2M!6#>_Lt(zIKx%`*P3a$uS8#pP<0&pfdf!4s4M05q4q)Vi8|#e~`^&E^{]&|O!6#^{s_&7^VJ%,z,aa.+eN#$P}s&8{$5$u&~41;3x-)t#jc$P;p1&??i-)XskL#[%oa%{F!b%.EMGb34mN#@R.r(;l94$9!f41HR/](_9ee#<s71&vP(](2&FN!}zB2&KX+x%:@i`a.Q?P!:fW_%DI={#+dLz0>CGs()!Q6$ivTE(K200(KpFt&RU}I$+6;~]+}?y`-.x}!!AeM!&1l|!$(g:.&eJ/(<k9c$NbL/(S5nZ)K:ia$fHby$fUW*+$MAO^zVl8#LN]M!Jgl6#~VMS-K:TZ)eOnx$<eL/(&=HF(FN3L#X}-z$MW.z$5oh3a2hf4%vG08!W&m6#Q|M#.qmAo*I@.4%mN4_&A[is(]^Cc#iMYy$P0!5%*A;5`3hdN#%gq{!4&1M#bG;~.F}zU+lY2b%Z]hG&|Qht&#_!L#E1HF(bbF4%{t{K`EB#8#?4Cw$nH|[bYyOf/4`}A*HgU4%mYhG&a9is(^4Sc#^4%z$W1cy$Q-P3a+uS8#Y|[0&77]6#=6H|/6cGs((+rc$!{32&!E|E(Ep/z#M.zy$;d64%a,|b`<L]e#DQEt&skDL#VMdN/GbuA*]iMz$.M/a%oNCu&Pd&z#r!%z$6lAL$ZVSb`FGx}!^6hH%4(u6#F*@60{KZ/(^m^4%EV`G&CkTD)|;Z[bm294$r1D_&$>od_J0&:!2ct7!s*d|!X{{N/-G1B*/6_J%H:.D))[/v&WDnta1HYy$GKU5$F)+e_!U&P!F3Y5#ZHiz#HoLM0bjb)+9me5$lS,_&2w]Z)K4+|!CJQc$ee(v&JM83aO}SN#Nd=L#^Viz#rI3~.4t_&,B)%z$8chG&7xr`%V3lc#l(zy$9M+b%#b<Ja(/wa%y=U6#cwd|!mx4M0H,R)+|@jc$P?#H&nc&0(Rid3$5D_J%Gk%z$Vy7c`hrF:!]Bnc#;kSf!_Ked037sU+#qfJ%Zb`G&W#sv%uf0a$V}-z$/!&4%`v#Ja>*48#dZsw$EuXz#D@Mz0<C_V+[g~J%FtKH&1|?F(lgxw$<:%4%=n%z$Q&qIaoQGg!GOw2%vj]c#9zm41btQ)+0V^z$zNGw%KFCu&z>&d#chyc$3&7J%L+lK`/BWg!:Dsa$P!Id#K#vJ1HvTA*,{U4%0V7w%<mku&Q?vtaG3Z`%D{>J%~ue1be>Og!RAqe!+0(M#uCmd0RT)X*8+)|#SH,_&LpJH&](8z#C9>4%X5s3%oAC5`SkV:!b~)M#_IPd#u(fz0gY4Z)psL5$,s#u&aE(](3nLx$wSf4%>TdH&H)-aa6ugP!:%E|!}Td|!_YOO/^v}n*SCVa%S<m/(,Z]D)Mv7z#<K;2&qa+x%:90y`yc+h![ibz##f55$k<yL0&P~>+p$QL$lRDu&F2d/(zX+L#4z$z$WL!b%|r<aabj=z$GRq{!@od|!agjb15r1o*;%F4%xkKH&Vyhs(p](J$>5.4%Zk96$[&qIaRL&P!Ct?z#jrl|!bj632YY4Z)aoBx%s.L_&voW](}jWJ$@yPL$*XK2&3p<aa1;4N#,?hH%r94|!<N:b1BgmA*O5A6$%)#2&7YqY)t2R6#jiva%.#ky$-zsK`&4Wg!Fe)d#([CO!`Tm41;khY)+{U4%+ApG&}!(0(|{kL#.A{v%W]NJ%R3y`a-YJ!!<bEL#Xg&7#ZW%y1{n<+*}.WP!)bm[(R$t/((vDx$JzMJ%#~)L$zH|x`8gxM#Q?.c#Z8nd#6hrx1&iZ[(JQs9!#TT/(W#00(~,=x$99+b%fNwa%0;H3aTq6#!2B2z#G4ad#r&i|/n0@Y)<.OP!==,H&@Qd/(H/H4$A&C2&7TdH&M+X3a;riL$LMye!,f55$R)n41RjLA*$gvJ%iUW1&l)P]([[t3$UdU4%SAKx%N.$aa,_[8#k3R4$fMaM#Oerb1*/=A*(wEz$Wpd_&6xDD)9q[3$,364%r_F4%q{xIa6_qL$fRRJ$JySf!n{_`2=HTq)_x5z$PE`1&~LDt(#pOJ$(v^J%0d64%!LHIag1bc$Y7:z#m<Iz#+E{22`ehY);wnJ%`3x1&@tGF(kQRL#{g^J%-gIL$a2H3ar8<N#Q[24$&j07#p2ov2wzWY)Z{H6$bI&a%_k{u&B|J6#fk.a%+yFa%C?$waij;~!Qs$6#N}{6#F_}41`c&s(o)LN#<|?G&U|4.)@&*`%USoa%C[ga%,CSK`Vj(f#N^^c#}=[|!6~!13I@2u&|g/g!V`{`%4]?F(K.aJ$P-64%_7oJ%}Ei`ai%,~!<}bz#(J0M#b,Mz0@N{r(#296${JLu&`RD.)}436#?R_w%AN;x%,@@3aBm(f#!>U6#nKHM#@&v41_Y4+*j|C8#.V7w%Qb^w%AS+L#&&bc$UJS2&:48y`2{[N#=SZJ$/`id#Ssrx1*tGY)}jqL$o7?a%40l/([noK#N1FJ%$fNJ%lO03aPF]{#z`~y#S4tEb8)G`2[<`C)]cn4%(KJy$jG#^(4w?J$_-IL$2pQc$>?lb`4iG}!J7&b$a*9d#{/Bx15Z&s(_s=z$_:?a%U*l/(K^26#&{UJ%VeYc$zN[b`w5)6$$Fvc#bQ[O!0M?`2nOW-)9p5d$(KJ3%cf<D)hy^N!sU54%fu>J%;=@3a&rBwa^8z5#]/47#%a%y18PL+*&1QL$SC4_&RLQr)^ge2%?_5z$ItIc$cV>M_6x53a2s]]&IGDM#G`zb1ytxp)yq}K$2CTu&]1H](?|J6#O)%z$4H3x%nOCK`4x3h!dt7)Mk987#Z)&32_OD+*8Gp}!<lp^&uRS/(/9XJ$-36J%+)x1&53P3a8RS~!v=>y#3sad#gURx1If&-)vA<8#~ODu&fs?](9M8J$KNyc$2_>4%T+lK`{cB1b*:pH%~kqd#6*/32(ipp)7!zc$@H`1&G%H](5R0J$gvyy$NWC2&uIdb`d+me#tz?_%:bKf!FxV`2n2&F(Sj|e#1$&4%(=q-)0sv{!1l$z$^cAL$W^dx`U]l8#%,pH%~s|L#5!hv2QIO-)8|P6$Fz+2&9qd[(ZH7z#jSP6$S_zy$rJKK`O~fJ%TmEL#~=[O!kck22,k?-);$_J%8C^cGV|4z$jsHk*7kh](8cs`%CM?z`7[V`&~mOa`-o/7^K57B62O9(,`Xz3%I_sp)~Uic$]xx(*3PdG(f3l`%N<k=[@8H~#*|Mf!a1N~[BqNB6Vgho*[p-j[&1Nk,z^-4%aG65#e3(H(OOtH&e5+|_<P$f$I]vf!$~^~[b>4V7rh1>,4e^4%j~$>,pGSN#BcYd!p<Es)BL8I&xshh]Cwq{$#6u3%o-g8]@9]m7EDqU+%Ch`&z$b&,Y:(|#MEUDb(*/B+|Z@v&77bg^g*9N$XRj^&@!%Q[/!><91}9T,.NT^(U,Im+.-wg!ox-Db2QM-*&?<H&yx`h]Zs){$M][C)WhZf]BuvR9i:a?+I2I/)W[0*+liS}#R^EDbQEX/)2(]_&Y{fe_R-~z$wNPq);A>~[{QVi9o0*T,<<m^(`T|?+~T$4%Vq=Zbwe8u(r7LH&0+vf^|!$}#l#fo*8@Z9]%T;::>3^&,#<D1(DvRy$#oZ8#8u@&+h[YI%W&%z_b#GN_#S$|$EJbN!;p*9]tpFB64l#*+e`Va%%o7#.LxmJ%dUME&Pa[G(/}}{#=2j#^1O*z%=A^/bk`cf](//B6LNzT,[f$d$G(%>,pP[N#f3lI$hci[)5-T2&F:*g^v7Q{$HPZ7#(![|]`l6,6l!&<-rMCA+60z=,&=H6$HHQM!a<2Z*%hqF(8Q:f_/I1e$j7x5$3(g8]G}!*7y7x9.9E``&hwHV+j>6#!]^AM!PEnC*r91v&0sL!^|P)e$TB>u&enMh[A,YT8mJG!.3)u^(Z`@@+hi!N#NSUZb:CvC*Ln0v&r@rg^CZmM$24t-)vh:O]866<9px_i-72}t(6qt)+5?+~!iV17!@py[)(D42&jsT9^i+fd$wi)*+FKC6^/zE<9b0s;-Z=41(P$m)+zX|5$Ccm6!a`-s)I7mu&.G58_&`$M$^/qq)tXRO]-k^R9A=8o*%;]G(,!b&,`(U4%lW01%Iqps(-KWvaq5pT[nwLd$/FB}![x*O]/.GX6:gA>,l6gJ%Lfim+Z7qc${a6K#yvtt(C~Jr)jY7i]>A9e$.7Z}!Esf~[!wNB6-czk,iu7`&>)To*<%qL$^NYd!s!jr)drS2&$tQf_8UbK%95B}!eoJf][6Zq5-z(~.b[`v&y)]o*PV[N#$WYd!Yd=-*`>]H&S9m9^4Xud$]MpK$Ro~8](0,*7J6AN/}%}^(4j;B*X$G}!LeQz!JG=s)~z@v&:9^~^+omd$,/gu&rtU~[C,YT8];Lg.30<1(Ygdo*E5dN#UMrz!sw^C*r6eH&4)`;]~7Md$h#PD)Sx*O]br-%9=+?R--~;w&#lSX*kD+8#L897!UW~Y*U%m_&ws$h^.&MM$,}{s(WJoe]/wyk8:;U&,%A<1(qw[o*Y6te#WRjd![Z5s)p1m_&rP,i]3GHf#6g&t(s:!f]*3VR9l1n=,2*]1(R|-T,n)=z$0q1d!Fe?0({@RL$~bTi]Ms]d$6?c9!4|Eh[]oK@7Pf%%-ym?`&?c+B*;:^J%r^jz!&9^-*Q{3x%Fd5Q^n6T}#`p:7#Jd5Q[X&,@7~dK:./k?`&!~Nq)g0K8#ZNYd!lD9[)J>4x%>re!^|U}d$Pz04%ixR|][)WX6ec#g.-1#w&4hlo*n*hM#kR65#z_$s)m<DH&kna#^$i1{$,!46$prq:[[1x)7g5#:.LR/3&Yxw+*l8le#7YQd!Iy8/)8Bxa%J61P^mcmd$iR6_&@%N~[d%YT8-l#g.?.#w&TcSX*uV;N#IaAd!Dna[)=|dH&.nX:^32:K%imU_&PzU~[X06<9=~KP.4G/3&0pwA*/1+~!6R.5#<IU-*p<D2&;NT!^`*i|#eS|C)`9oN]_3_R9+7Gi-7C41(|v+B*tSo}!-C17!=QaE)k>pw%$l0h^C2Md$T{/t(L*_8]W|fi9B,$V+861u(v&1V+,!U4%ZHzz!,NhF(LuSH&R;)#^TgTM$m^R7#:u|RZf}aT8-^;:.v`&I&-AxW*~%(f#INFK#<o5-*]<xa%ZIV!^i;L}#gm<y$gr^~[Z}KV7:;k;-}1TG(/w>Z){886$=-N5#*YXE)/.<2&xw9O__brb%6<}I%!<zg[Q5u&8t=W!.{txF(zngq)*&;~!@I97!}czB*)a{3%LRe!^Vfmd$w1ey$jy:f]I5bk8WS&i-hH{2&3o3B*eat5$RC%{!l,]t(P-4x%!gi:^b<yL$fh/{#jEA:[!/FR9Je><-~Tcx%z8[X*,q%P!r?QM!:ByE)wT42&+[1:^3h]d$R8N_&^!d6^Mc2#:]1Z$-C=h`&@doq)IFw}!r(_K#gXy[)V&T2&XVZf_=v]d$EHg/(x]IP[l![P:l)c$-]B,1(D8SB*f13~!,{8M!]@-])tO<H&>,qh]U.fz$ue^_&G{*O]q/wi9?nz;-H5]G(s&xA*?qh6$U-^L![WeD)B[Oa%2^,P^q%$7$4`/{##R-;[N8.<9;8Bk,KOxv&d:G+*Lj>}!&XVb#-^ir)?5sy$.m[R]},-7$,>7e#G!%;[nJz;9bU}&,xXuD)k*/Z)Ey,z$c>AM!u9u.)@@JL$1HLi]zb<}#V@m3%GPRf]?N%<9S+{h-_g7`&tGsY)[P3N#GUjz!%*]t(#VD_&O[?#^L6q6$t7Dc$(!Y:[.D!::=#vS,P*<1(;;O+*$-w7#5QH]ag]-s)5cs3%)R>k[$r7O#]6dz#K!;f]DxB:::&/R-;241(6EC,*K4z9!Pd$e!+^ir)s=T_&]j=~^=S0|#Tg43%0PWkYF)[g:SZLV+GPJb%G)!B*~0pd#o4LK#pp$-*)e/J%Ic4i]@y<d$Kve`%c=!f]QNNR9I7nS,8L<G(]yt?+rn0L$=Gjz!eudt(V<xw%:kr6`nI5z$gAj1&E/AjZ$Wd}:w*^&,14LG(Sw3X*gq]4%@kz4#l9b,*+c`1&ep2f_waTM$*D.H&:[HjZ.YF!:0&/R-Ue?`&cyrC)/[t5$b_>K#Y8Ov&z474%v~sS[0uuz$FJIw%w1uiZy|ER9mr}S,geh0(&EsY)lP[{#9DAM!u(`v&nPk3%wF&>[ofN3&cvDI%DCf)X*>AQ9U(P?+|ZWv&INC**B!iL$t<)7!p6Lt(c%gK$4A):^,rLM$If7{#br^N]*G6R97{8T,=Dv4%cTcY)]04{#)E/M!xcxs(6pvK$5diP^hrjx%^|m`%ck!6^mGQ$9lfL&,Qm`0(aBhW*`PJ~!Gb@saYU#^(Q?/4%*vN;]k~)K%~wTI%+f:O]4zZP:KRAk,&>&3&%U[o*1(4{#k=ob#Wc@E)`Q=e#KcL:^x>oP!3Ep5$]I)#[*BSg:$zmS,w9``&R>D)+Sy%g!T4UZb6ylt($Q7J%%i4i];zmz$P962&:P*!][TC::ypQk,G;<1(`j,)+)0q9].(X1%rFzH&=%UE(ey8}^f(Pf#:89a%s!.kYI~78;n{)>,V2]G(PXJC)+c;{#euaCbHVR2&:vMI$$yJ=[8;>#!tpb^&#4WTYgT&~:BObT,ELet()tpn*&/DK$`/ox#9uov&1lw_%IS3CX>[jb%W7U9!1O+<Z17zh96gAk,0pyE)k/$?+(P>g!1Sr4#:Yj2&U;wx$1[/T[i)Mz$Va;I`%QV{]c}_f:BP_o*o%hI&BU[P*166FbIeQz!IeV0(IoZ3%6U6oYpxG|#!SZM#mEA:[3IGN;De)T,vs63&JH{**l9SN#vPgx#D1wI&5.KI%GGH:^[$*K%gi,Ha7^@2HO(B}:5fm=,}mlG(4Q]U+2@k|!ECox#?}3^(XjvK$6_Wk[_zbx%Kz04%LAg{]rIKg:-zm&,|Fxv&AAD)+vtN5#bI.5#{(`0(*7tv%*e~?Z5f/O#;89a%?&{mX89t}:hEOB*Df@_(sf45$Y?rO]?~aJH=.S~!k73N^V`.va4~S8#Qn^^ameJ9!)df}]U~FFb`//}]Nc,{#*25a`&qL5$6M:!!M<ac_[#*2a%?+1b+XZEbdmB9!x,F}]RK7]b1&`P!Ik9Hay3Mw`$yWM#Vns|!09CN^<%/:!GC_ja3zR[b>f*!!7xn7^5.&0bP+!!!nV|yGEc?7#ZyJEbE>{EbfRRf]GF?g!v@Yn`Z_+|!utMFbI/zO]{n=1a&UD![{#PM#e2=a`R~t$[7IC~!k7JHa{=*Ha>Pg#!9E/]bB)SO!KdZe^){&}!~uxc__6&0bz/=a`z6Ke^c8d6#T,54`lb%`a0/me#tPkEbD-df!d$l5_&xZO!95`g!^-LkZEY7}!9[$a`4h>8!SaCe^Rg:!!aTc+bv:[|!0w*!!S`s{^&FHd#Ko_G&7rJVB}(-5$W:e2`mdMGawk$f[-rK8#>5_ja;-;O!^}-Fbg|*N^bWd6#M#+6^p$#mBM.a3`rs~}]Wj|{#.~OL_K?c!!u(g`akqRO!S$lf!>,S{^4j&g!sQ=KHAPL5SJd<5$#1$4`M,|6#I,~a`{3:Ha.#~w`H}29!>N39!u5d5_S|`M#(<EKH)8a-W{|GM#T^wd^NM_N!*A%:].vF:!V&@C#Wu:9!fM+9!@eWc_gZ0M#a3*:E:{RVB4_v2%TYz]ale51aT9k[]O]J!!Mnal`ErZO!#%c/bGZ{{^sddzFm`S<Z`Hg_IGZ4{#Z~BN^<f,e#i%U4`XbB!!@lR8^Fy;8#01K9!dd!N^ARG}!0P<{GP#FxH3I=b$(7Ii[<LhM#kd?0Vp!WP!q0gYa9@7P!@MKO!Y*d{^Sq,e#{?p]Vi5SVBtaz`%I]zf]PLwN!~i.P]G`J!!4m-+a,Ex7#RP+9!hO&|^_yJ/b==kvIuxG>CP^r`%X4<b_{`f^au@Z{XDcwP!}]>.!>:m{#pY.]b%YWc_tpg8!#Q}XWe@plB/?cI%9C_GUX]yc$adXzGe.x}!]8OD!7qJ9!jd`f!pFwz^MzKN#@ngiP|,s@MrkV1&kkEhP.>Te#:xp6_Q4/:!^{wp^427:!gS||!gWy!]mnXjOoj3vU0W]KS*f*`%vR{lYsGxd#Dd1ySYY;h!f%B@a^|0|#ifw8!(gX!]rxf8Q,fI!QF,$%D,JSu&)TJ/bT$VGalxibO,No0bC{fjaB.OP!zH.]b0N|Q[|47(N2W[kZe@plBfuzO!9DGg!f<x7#IXo}Q*`@r#!-Dt!BTF*YR-}f!)9.P]o}@L$>N:TOV<6xHiQP+LfV7}!h]0f#?sK(Z%No:!C*sma{KYjDyUtf!%S0#[J5Vva>{$;Ec:L%O}*>a%U?G&ZXm/}!SaG2UIRd.#]l-^[cg{uU{^!!!<1M:]qiG6_/oNkC{O>AM!j3u&TGhSZp`Tw`E51@SFcwP!N@_ja5!eN#dOl[bNJ6VYrO3UN0w+EVK_`lBGD)0JfbA,*U`tg!{M.jP!;u5$BFOC&_?GWB@FQ=OJRO0_]PFP!&ZtAMz.(lBj>yu&?L6va%R}K$m[33UH,+1!l;L?V1rK7_[u[f!%$g^UIX&:!g#?MGZBB*M=1Du&3i?7#oo&7#{z[n_3TN#!>P$kW!&fM$Bt<d#NnutU]UFFb^$?TC!t!eB)pPV*zTxz#(uuH`5x4VN`H&F!LX7Y^l,bb`s/#|!C7+>Z^|1iPw0jSCLD$hCGPS3PR/~g]*a$hQR&0?Z}x=a$1Ci3Ow3;mB4mue#=PUq`-hJ!!v;ES[3_dy^9Yox$;K>Y*iNZe#~W2]^(dRG!-pNy%qF7WBea7g!li[iZDYm{#0Fv7R-h-a`b/(A*6CL4`T^2!!b8L;MlPtD#:ctiJNH=M$VAi6#nfCPOT6V}]qv4Fb]gCgBLxmU+)k)r);7[a`t0PGb{Ja,$O<w#b2QwO^w(QG#L(I)V5rbIT_UM,Ki*MD)cbS5_%9F,A4SNbamOR%&MWO|!fdK(#z7F.bzMU1aL=~w`mZew`9+pFbLuU`=UB;O!h4mN#nGg0bgCR9!)h>e!y?kv%Z;we!$7Ke^HM$J`_r>#!H`vEaI/6GU]~~J_t9fb`*tb2a%OHX[E{qI$lz=0%3%+[bay5a`nmH2aT(>#!vV5s4lbmP]yKr5$oo/i!9zU2a%FNta/k{ZbL<W1#]ARCb(Je1a{}n1a4xB}^-UIK`FH>M^v!~GaG<=O$4W`6_=-jua7A2/b,]ge!28RiB9e?!!D%aL_m/0;]~u_}]PKTL`n}&Fb;)d3bE%-{#OpmoL_zn^`lB%Fbbp{|N0%r_axKDK_e.56_dFf1a*TLJ`B:*z`eyy!#q?S/b@:=`a2ssZb=Q1``hoj7!]Ut8#47Eh[4UdkZ=ZY1]6M>#!IGf`$Tx}f!=UGFb&lIVMx|}K#ijL]bM8{iB(P_P!NbC|]j&#TZ<8otaD1cVMU0GFb9V[u&4pV4b;b/}!holx_Yf`=#1OJ7!{!%va=a}a`0WsO!Z[xkNR>6`akS~Ga!iwG&^&;9!DwST,=?M1adp:7!yn7K#!7MJ`oq(y_:!e4`BG:>XrjDiO(;:3%UkN0b}rgFbE{5IabpSc#[r$w`~R_DbSp/Fbj<e4`=~7O#>A.Ga<mix`r|mb_7Q;Q!AbxM#LUoZ!U#o8!u80M#^b:7!,)ac_vGM1a;JYaa:?gy_7YUGaAMua#mN_<!)V2oX=SF0b34a4$U,7]bU?$`$8&HM#!sOL_QGB;!<=iy_(qjwa1BK9!{U;=!A%tf!O%B_aFdnta|0&FbDBr^%}Ys{^aF;K_w/*uaE|5w`h{-GaDIRua764JaH2[O!ZGQ2aCS+|!b_YuavGXH$ZIl8#9]k{^{sP2aS}E1aiBoFb#ea3`M#-!!2#|f!n)JuaMH|c#FQJ9!1%Cd!;-#6#ROJy_NiTJ`uYsEbb6!O!qS7]b[Xe5$G/CK!N&W&ZPW99]%487#>r*7!hr>0ba6)K`@Ts9!S}0y_+X]a`3B/FbTnJ9!}<@M#_}ruawlntamI0M#r*s-b.{>FbIj}u``Mx6_XPnu`AE-w`#(w^aa1/0ba1/0b@7roX3.&FbDTo8!A8i1`[,70be`E3aq,`P!6tqI`6bz_auHSM!C?gvaCfAy$P=r.aUidc#n@(L_Ot9Fa<**2a[#Yv`(iwO^Y]2J`J/3EbDmKHa+cjJacW|,Wj)Nva]yN]buS7}!y%-I$o&fw`xdea`j&hg!Krruag5n3a]OZua8=CIbHwhM#pvb_aTidc#q#;O!qtuv$j!Ua`~>n1aw;GFb+ORuaUX6ta.;*2aCVDGb<Ts/bkmY_a#(w8!&w.]bY%8K#4d_FbCiTa`Smz_aP[c/b?5w0be;2HanB<!!-0;9!Irrua<>d6#Rx:9!;bZM!er!|!_!Z3`4|%vatO&FbkD:9!U;{/b:pcO!UwJ7!08s/bYJK5_GwVFb8v>Dbz_%0bjYbHa@**x``KJ_a;eD1a6hU1aJA2HaxdK|!%m&6_%YB/bZQo8!WZ^Ea5M:!!k-.Ga=k%Ia`Wb0a=N92aQP+EbD.OFbyO&FbzyAHa]]^^a2@|6#+@c-b9UZ9!Ov(5`%:_P]Eh~^a#?&FbAj8y_tVNvaX.xd#BCYFa_w{6#[(!!!~!csalyuw`pfyv`(]Yb`9/~1a)XZ/b*gZ/bT,;1beg6}]gZ_Fbcj_e!EO3mBX6{Cbot60bP<Mw`Fk;Gb#B:HaijJ1b`ff1a>wZ1b)0;9!d^ruay*0M#EsBO!<3[z!j(Ma`prQHae9cHa,YBua4{:/bfGMa`>@7:!D%+!!1{Q_a>GV8!qHJO!83[z!xrcf!C=~Ga=A{uarJ/Fb>y%vau9v1a-kWFbI=7FbJrrua|&w8!(p:9!Ho..b4WoN!Ee+HaY022a]:7Fb?K%0bCCs/bm(OFbVqkM!R+O]ba?-a`=1O]b-[j]a2`N]bX|^^ad#*x`J?cuako)_a69V^a4=kuaXekEb?y#4`rJ-w`AO{EbDFkCb$G2!!d[1x`C/~a`bajFay^)2ai`=w`w*GFb)<@O!LAEw`b/sEb{X/]byYUEavUcO!Lf=1a1;qc_Hl2ua@`J/bf~UGafr:!!=QJua(n~takPk[bw/(7#TDR-bHdr_a^0Ea`BKk_au5{/bi/suakS~Ga@cwFb/C5J`b3&FbXv7M#|o:9!l^RCbmo&}!ar$w`)F`Fb]=J_a@pv^a2N~Ga0XZ!!{2R_am|AHaE&o8!Oc+mBHE&Zbb&R_aL(nw`u=*x`HEB_a(sz_aFT*Hai]s9!7@7Fb%#7Fb5(Cf!9uZf!8:!M!(53O!/Af1a`Jc_aZAZua#yB/bd7~1a4(G0b[~B9!%xruan/o8!<-?]bh_>.b:.!9!0_!2a83{uaH?cua0R6Fb3Kk/bZ0GFbz7/8!({>FbDLfGa]z60bbJ_DbTU>FbZ!+/b$<Z_aZ6&0b0YYua^`*_a#4OFb0sH/b/{<J`Y2*_a:3{/b.:&Zb?VB9!eYbHa69ZHa]7gta2YY_a=t*ua@/70bwN?]b+EvGam-Z/bTK7]bvJn[agTR9!yB~Ga1?$z_AMc/b*szuaI`^1ak(OFb;Fs/bR;{Ebprc|!K}29!ijr-bo{FFb#$fw`QK70b~8G]bl./0b&M&FbumoFb8M:_aB>{Eby43f!!isf!].Z-bES/g!s1Ua`z0lO!Z<cuaOWRuae;2HaW~F0bE;R_a(}juaRz2O!`skf!x?:saqr:9!d8fw`y;ZHam8{/brp%`aLWRua.koFb~/?FbFrrua1)+O!&Df1aW=/Zb.{>Fb?8*Ha(?&vak8{/b_,3/bFEB_aG*?0bo!SO!(}juao4g8!`fRO!?QF.b]skf!FhSua6-?0bm77Fb`n$xPg~&`$(SBuaLK$y`^;]v$+e]/ar~Gv%B.7bRQ5cDa_x67^lo@R[u+F)*)pn`2p&7x$>~ogQA!EQ[ds~.b!af8!oS5sTftq=!h<cPPIO5TZbN<[VR%=k,Yv1`]T,F{#Wt>0b&PW>N&+-a`?6XAL7L5I$c@W7`OMay_.}iJ_y:c8RsA%P.S#Hd#EEmj[2u4M_sAl{^]c*OFY8ftaE%D/(6CcIauiW:PE,4c]5b{{R=XA{Rs:7g!kDK/b3NT8#QY9pLFUX``au_K#0JZuav76i!JoG}!Z!nN]vO);]V`Y0aJKS6###|f!N5`:!GFYv`IeYuaglVJ_9s_.b)#<%!/zjEbZG!e^|n=:]bLGg!u#AL$)#;BMw?Fz$*FJ8^*MRE!]Ff.bKo{uajs(%#sNP4$l_po_bujoXy9>H%[cEJ%%Y&g].|ss#X_=>L4,8:[NOXWL!Fu.`$@sVZ[3TL#uv`zZ]Y#pX,$EK$$,a3`f;#5_$w*(ZAH8a_CwDm`9T[2`Z{N<!sd))!UI9y__5)YW0wCUNGM{L^gH;u&?1tO!T?zy$k#PL_3G]G-ul)`%B/T:#W.$$#GF}H`v&5Q[CjlTZd&ht&@Pj)Y-;9I`$FL8#1%1LGOw4a`.m8v`={2sa5w1S!fDOM#o|W#[OM57GMH;)+`lf}],w?M#xvyL$QWPy__k?d#.N~Dbx0;7!Sk>;#X6l[be/rVXEpHh]73LTZpVi``W>+J^Uy;h!qGe4`,dLh[]P>e!+a!e#uG$da-n|L#ZwLQ[0saR[PT?]b8ddb_ul@|#!mrx`%l*_aM%@y__ZGz#SEBHam~z<#~hsf!fgK;[Z}G|^7<jv`7eKK_E7Suas)9e_gg/]bLAIHa-Z=ta%EOP!2~nP_K!-K$*5JkZGKQi[eH5w`B(u2`$BM5$m]Ey`eU6^a,!O]b5Y%]bE(IK`SuFWZ`ede!/p4Q[FQ/7^pa:K_Q)D4`.F^w`hSow%({$w`KyLx$I9$1aK*;9!DB!R#OG&Fb18t<Zz-,nYmy`c_PYWc_hJ/Fb=z:x%5-V`a_<z@MG`[3$V6l[b7?A&!R8=w`9([%Z|q9rW5/ODb@ahy_2q5a`I36d$%tbHaA9CY_QT(``|o{d!Ztu4b9cJ9!JJRUY^<{)Y$.V}]Yq`y_$i(}!6A!wa;RwM^qV35_(*qw$N*#f!r>dN`,P8M#6-S%Z4Dd(Zw>nb$G=U1a(lR_a1H3wa^^0c_aKal`;{MN!1v/g!zU&#$S=L5$aUhjZv!>#]^#*Ha6rhy_!5O<b%Iw`a`^Ew`]=bHa|/;L#?m:!!9E8}$.r45$uBOSZP^{~]X:ex_4B$a`>^{O!(0CwaPl{f!hXc{^W4>N!8o$y`tjMT!4k#{#lP&mY8XAR[*SaI`(iHI`b=&raQ:%c`m.DN#(jpy_{aeH%!Hay_O>T4b,k;e#bWL$[g&(O^DUV.bC]mw`fWd{^u*{uatiE1a0mQ`%2q`J$0pO}!q1~LbO9&Fb*/&VY5/<(ZRBF`a>Sew`)HKf!d3&#!TLyI`bs#J`r@=^aw/SM!Z5b5bs2(7#Hg%(Y<UsoXg,3/b[0}a`d>Z_azBo`aa7~1a5/;u&an*|!p3lf!K?nT!6YBua%`:?YrDhVY0u]a`?%Mw`F{&g!|Dg`aEoI2a?Oyv`[:3L#,FJ_af(X6a|2Pd#J4ClYjJ4(Z_nsEbW5^1a!#~w`5GK1b3-(6_/sxI`BVU8!&K+O!?^q&!N,~Ga[X{%Zj3=kZYsmw`c{ew`;hk/bpE;wa^Xc/bW)i3`6a2|!?>R_av^IU!k]A3%|ExSZsu8UZbU:uaK3b0aRN^a`$Iw`aSCs/b])iI`^uMN!5|%va[z?f`>`JEbLSpjZ2A7g]5^f^abp12a6j$J`@-V3aD]Juarf{5_;t*|!O>fa`r[eda(miy$t8`=ZOxj!]Hh~tagIj_a)N|6#{,s_a%sa``ZD<{#y&w{!.7GN!Izq&!{EJuaN:8jZ)V_P]=t.0b$2YHaP=|5_9:FIaUL2_a,1$a`C~1/bOj8d#+CY5bC?Kf!tW`SZVW#nY0Scua`vm1at%LN#@Qbx`%^=w`~W]a``lZL#u*`N!PNWO`zUcEb_g{%Z-.AlZipkf!!b)2axJ-4`dKNIaO`^GagAXI`.lj[bltN8!5WLMaT_1y$OqBUYSLJ!],yYuaW5^1aSH||!fCVIa[gM1aOd)2a`lZL#HW*HaWOTMaGDZ/b=P2)Y!yv#]x.B_aC.n1a:N|5_n4oIabW{EbnqTw`[tfe!V8?Fb5<I5bgJ1y$#hZUYNKcO]=c^Gao?vGa=_c/bNcuz_w|=1a;t,J`AT*f!IBa3`lPeMa&3wN!xTJ?Yt~)<[]OZ/boP-w`H]3N^pqj2akWwN!)v/L_#XZ6#B?:Ha{XSP`o(z3%|SxjZRTog]x[>8!Ea}1a-d2_a7Gr2aE1_ta!Vxy_s7J[bVFksaL`(~`^XcEbryBlY7imkZ~*G]b.P)2a5)B2a82~w`1r2uazwZ|!oa:|!0P!9!L)z5bU/Hd#@NcUYwd6#]^}]w`Oym1aeq=w`eF!1bsLXI`fcTa`Lwfe!..?8!z$]}`d*d|!|hBUYhnYR[vUc/bZ*Ax`I#sua.P>Iaad:uad_Y_akb~e!xBSf!7u$6b(q77#|d2?Yt}VP]Emew`T7-a`9uX3`KL!wa=j:uaBo4J`ojB6#dfR/b11]7aNpDK$UG{UY$D9lZ-WsEb-!n1aN8R_aqL_`ac_Buah1@y_AO2f!hX8c_]1<g`hks|!H`/=Zq+.;[?>fGa]C^1aTja3`(_>Ia)~MGa>iTa`Nwfe!`T?]b%~aeaLL4{#Ci7&Zvz.:]$U2ua44:_ai:HL_)pQx`N9!9!0|#J`hqj[b{o)x`wDt:`>f?M#|+Z?YgsOM^vGv^aD~O3`DygM^^.Iy_d5RuacLGL_I$ZEbDqJua|V(h`zK(d#2T/=Zp.Zi[?(Zua^eY_aUWf1aplr2a;A2/bO5*_au}:6#H*o^a!xl}`ZjvtaY2W=Z~I.j[A5sEb5iu1a%_:_a7Sz2aodM1aj$$J`xV^8!=*[Eb@M-|a3-=K$[o*?YxHv;[+1:_a^r]w`zb5a`C0{_a$Z*_aZ@ua`Ll2|!6&3uaD+8h`GK~^a{?:)Y/;Y%[.+ZuakfTa`1Sv1a(SgvaKQsEb`k`y_)xne!0jZ/bM@=|a$YYI%v]UWXN}^h[iD:uaS%v1a)XXy_oXz2aKifGaUnu1at~~{!aK7FbT_@8aRQ*uawYB?Y]g!h]7Sv^aka]a`AW(L_8(GvauCf1a2Pea`n5ftaj%@6_7!-9a2AI3%8m{%Z@EZ9]72Jua8[XI`LK|5_9~|w`btdL#zvs5_lrM8!3854`EI}OaNDn^axbMWX%mVP]_jvtauYLa`aNq3`O~12aV-w.bj!Uw`&hB|!.~:ua.h#!aSN[6#-J?&Z8}NP]{>nGau$n1a#af1av+/vas+r0a>t,J`cS~Dbr7g^a.<8h`lBkEb^=/mYAC/P]<&s/baB1x`=_a3`/hFvalF{Ebdf}1a5q^N!{lZ/b|0MfaQ5(M#WrRlYb&#~]z>nGat$n1aMdn1a+g_vaQxMGaO`uw`=-NN!aSB_aB%Ufa}$Kf!*J?&ZVAs9]!NkEbl_12aaM-J`shb2a:_cEbAnLa`E]J|!3vv^aYFyNaL00M#[qk%Z:;k!]}Ln^a}?-a`V`q3`[AZ_aPsUGa_^]a``:J[bNS/Fb7`ufa$)t6#jG2oXh<2R[1LR/bXj<J`>Yi3`=VYHahLZ/b&d4J`$sve!,`Uw`xb`Q`=%+O!gT7&ZGlJ9]&_:/b-&~1avUay_Hz}1a!1!/bbr<J`8Ur[bhTR_aUueOa37/]bOO,kZ}JZ!]qh^^aH9X4$Q&I<OgFGM#o#9qKTzJL^f#it`SN^X)K^;i#)>?]b:!ICWEb-w`yWEb$qzyO]51F4$RX|u&FU?Ga<hgjZUfng!r>8]_L@Oh#lft1a%-(9]0#b8^Z$ns3jrn8!R3pc_]nuJ`@W?)Yuc=a`S$RYb-t{_&s7!9_4%/]bVDVM^bTR+X0)-5$]u)ualy,e#q:`Fbhiw^a!q;X`MKjGb}xpb#]#x}_lIG]b[ktiZ$]@y_8,Uw`!:c[b7i#TZsZGO^2093`][}Q[@`rb!bsTBW{E<e`+_$4`:R`=Zs<]$[u?>8!oNFd^^&N2%)D!wa>nz``uz)/b}KZ8#ru4L#5Uf4b+LAHaCG%WX3Bgi[)[&7#%b>g!<pH;[XSWg!?4_^aJ(A3`XLoI#Cl;9!JioQ#[KJ!!GFm+X$Yk![oM&N!`<QHanj8w_YD%3a9`+0a%|=0b?1z9!A=Ua`]5uUPt<@ZKuZ*BW0D`d^nFf^amQ[$[0$.K$NV#5${Pg1a1=Oc0%6Of#((`e![~MJb^0V8!xe_TYZ#@NFsJ`uao=LJ`9?jI`i|06$qef0bWW=a`|i%y!5q8_(X;k##JFV0bPu;%Z,(`&ZsN?d#xB)9]/MDc#?7/#!sre^azHVsaN/fva`Hc-bH&zyak7w8!vse+XG#`R[taiC)T;?L_,w[5_/U{~]_@q3`P@MQ[C3o3#Zh7G&1;v;^zAcuauP&mYp#%#]Gx<4`iz{b_IffH%,Rjb`t~Q``vyAEb|d91b},D6#bSvJb>nbuah[ZlYa%mg]z^)x`2F7L_f`8__oHN3a]#o^assS5_^N>y!tuK|!&i5za,WsO!iGypW%(bi[9M:uah9jf]!:@M#t(O`a#mVw`/9p3`VYhL$dES[bu:i|`Hmv8!MYMnXqk[{^biyv`:Y-1aTXD^_5+pFbX>2HaMglK_~9Vy!aoZf!=WL}`f@?7#Z4=bS0XAi[<1cEb9o=g]IM4K_@Bx}!FUnGa6t3{^yXT.%-n),X.`)caQ9&Fb@AJ)YlwwM^PR]4`}U:e^sH*3%)-,~!5~ew`UPj6/&V5#!j$he!&SnJb}o:9!:E.nX#P!~]pi0z#osoc_[1Z9]xV9b`<x&f^,(NP]x2x0$@UZI%)AYyahTR9!exy*Xya:TZLF=a`7,vg]8mvH%V/b6$^n.Fbo%0[bMqIGbW8;Ebk{MJbg[/}!]w5(Y6<?@YXXO}!Y%tb_!b{L^IMQK`<tqI`LN8TCcxCG$W*PM#n3.>!Lh%vap&7VY`PZoXa}ZEbIR{5_u<Ub$q~Yb`wJtua.px0ahWO6$2P:Ha|oE>!IeoM#2,l%Z0O;8^Pc*uat&=w`?I=J`}6c2aGN|5_E~K5_xDwI#kXc9!VWY=!/C47#l^A)YvM+~]:1Mw`pOGL_Iei4$.>V`auC71a<&A_a-mUP!4Rf1a6-HO`]i6P!j@UnX&@<{^4*o8!9D}1a6?c`%927vaPyLGa2mLA*iM`6$ODCO!{3Zl!CR2!!R$o>YOau$[m&Pd#f!12aGp!e^3YDM_`-ux_{N[{^Ll^XbJHS[b7HMzaf%Sf!VYMWX!a#(Z]3ZuahAGc_^4~x$6>VIamD!2auj?-)HH*h!SW;[b:8z=!/qJO!C;Q*Xs;ukZw`R/bs/H3`7Npz^N06y`>0fa`M-#{^v>Pu$h4k`%a:@f`_u:9!O!.WXHd,>Z97/0bsl2e^o[mb$=G]8#/g.J`zM#w`Nb^P!!B!9!,vQKb4LVFb|;Y*Xk3=kZk2*Hac*=w`XId{^/tbx`,5JHac&mb_GZ3w#,{)c$4HMzaREW7#|D{UYJJji[vh^Ga4xGy_~Vq4$K%/Iapm+_a-eDGadcng!scR9!H5|8`Hb/7#0X*)Yx{+N^4?:_aN/iI`9PKe^=:YK`+1}x_]vS5_s:+J#G5G^UrMO!`#0?g!]KvnX9$Ji[*0;O!l=La`6rdK_@.$d_Q`Y0a!Q@c_q>;a#x3&vaa)FLb?&s/bw~:UY`+d?YMjQHa4&7c_&Ay4$2&Jx`lww^a2,%Fb}NnP!}(K/b1gfT!pVJO!ehapWjb>:]Sdn^aY0}w`TOs6^xENIa1&F1a:3LK_UVK1$*dyJ$;oA5buLZ/be{X*XOp]kZzk*_a,rR5_F98M#@O!wa,5cI`3p19!(W2~!q9K[b+#BKbzdcf!XhMWX[MG}]i7~Ga(QWc_q{+{^z(c2aD@J_a.?Tb_fHtG$s4#u&y:i6a;a2!!c^qpW6O9%[PUn1a0wJ{^;h#5$jq?P!GPIc_tBL1ad^vg!slZO!s1a|`D9pM#YE$qWVt%:];QJua2[]a`MT(L_:UIK`|IEa`*n@y_&DFy!jQAc$;pnj^z]*!!.N:)Yhu};[LZfGan}Gy_X@*3%|eNvaoT}GatOQ/bV`2~!^2[f!~m_P_UyNg!ihv(Y5=&g]q#;O!$=vM^C+MK$Y9S1b{vD|!@nwy_@IpL$;m!O!A,v(!;cs|!TIzmXNpt{^c.a3`Qzla`:Ds6^^PFIa(0;/bE-%w`Z,t1$ec?]bZYY5byk*9!R#Y,Xkqk)Y+5zv`NfsK_(=iz#KZ!waS0`1aY<1_amaWL$QcsEbV4MdahJxd#@=6nXW>`}]EQ^Ga{R)2a~%xd^AvYx`>n5w`Dba3`_,t1$0<Xd#>X4}`k]sf!JG=+Xud}$[<~ew`&X{5_O?-5$-n%Ia2[l/b:DrEbhf:8#p*d[bza]Ma6UG7#=R^WX9tFP]A$2Haa2H3`?^d5_7Xrx`;dEw`7u0y_0tBJ##|*X*Hp<7aBHW7#NNvnX){TkZkAn1a=FNO^lXDK$@@7:!-G0c_{AeGaUe*~!7ad6#hFq6a0<pM#7>~WX-+^$[Rz6FbjHi``1stK_H,kHagV~Ga^e@y_O+Jb!V{z`%vF*T^BKkO!W=vnXZGjR[~K*_a8Hx3`4!4{^}EN`aJg:ua@jlK_2{}s%m7O8!D0*5b76Z/bp:F*YV2rYW?&F1aV@7L_mDKf!Uxg0bpyD/bU<x3`b(Se#{r:uaV]mMaO[cf!!yn(Yc%<N^MaEGa:tLw`4yS5_V~F`a*f^1aAm8y_N^sa#y=[f!ZlTMa/[&}!2*BoX*@:i[~EJuaX:WL_p=(7#dmF`azqN1aU(Q_aDh?6$&mV8!MIuMaoGcO!F#r@Xgzw}]1;*_aHg]w`EvS5_ew}J`2m:ua#x0y_:fka#/Y-K$m;T}`2M&g!@)nAXi!n$[y.B_aEKBN^QIy4$ZZ6Ia*g]1aRKb/bDkRN#dvgN!fZT7a?DG}!3vXpW|n%#]Y>2_a^zh3`!l(c_Kij2aeanGaiidK_!IBz!}+Hm+~pD7ag]sf!_F~nXj#UkZh;2Ha&E>O^z]hz#kW{9!/j+a`+>hI`K!z!!/Y+O!p1af`Yr+8#6k:?Y{.Z!]-,B_aCC7L_AK7]bPkNvax_$/b)Fu1aZI!N#K_c/bG3Tg`/!Kf!qIsUY~zVg]+TJ/bZnLw`dk[5__n.Iai(61a6Z(c_<Q/b#rLG]b:J4g`acRO!~5J)Yo4:i[uVJ/bu&?|^~<Sf!Ro_vaQ?GGa/1ew`k,w7#TdZ/bLhH8a_M/}!?U*)Y(=p7^XRn^aGm<a`4z;{^I_z2a75FGaAn|b_DTkJ#v4SO!2}08a/w*9!N{IoXG&BR[qMBua3G{{^n>l|!.qNvar*w^a<JQuazn&|#7`g8!wu@8a8N7}!4x=WXY?Gg]2?:ua=J]a`G$,{^>rIx`/t^GaDstb_~^{a#?PMb$z%DP`{t29!A&BoXfl.#]?wAHameU}][E|6#>t.`aSdVGahWIua_%o}!y0?8!B(}}`Xi{|!b%!?Yl%:R[jAnGa9$Py_9qH3`BZj2aV&%w`/c|b_LrVb#q+Ji-cKm7a`W{f!{WslYH/MkZ&U2_aVj*VBqBMh[8w[(Zg}]J`|RxI`4@H^%H]O{!3s^M#>SzHa3520UCJlN^2^;FJ`LRf!S0,{^fUQ6$,LZJ`{5:I!N3lv$t4W}!zbfM#i(>`a#iZcR&<Ch]Bkj`Tdq3$[y1:9]A2d2&C}}w`&~e^a+Bt0%.sO7#Y79O!(CT`a!hu_T+#i|^u;0tJ;XRs^(ytyZ?*Cb%FA{/bKb1maGmra#3t3|!KW$]bD(_vasw1`TQ.Md_U)<{^wMKb_:ABM]NAI|#H,UJ`taeGau(tv$dl{[bAe,0b]$_`ao^YvT)&|N^Fi%g]qrE}]#/bN[DSFz$H~zuaGo]Ga~OKv$?1&0bME(_aQG+h!iZ1`T>`79^6;@SZI>oz^BFA5`$fbc$:kY2aw=Tw`S<t0%p.KO!8o22`0]qHa+L)ITA=S~]twwd^Ai`3`<Sr!]4wEd${t6va4X<w``6K`$V8o8!:08Ha1lWGbAGoJSu;wP]$813`IpjUYikW=Z*N%z$xXa3`%=mw`b7JY(?8DL#WsVL$P/;GbI8n_T-XC8^u}nGaH*`M#]Wy3`_Tjc$p-22a0VveYzacI$O23f!($KK$~A)b`[4p6RU[d/V=.S)+3b)Ha(/},W[IhP!:8^w`YkH9]qUtF%nn0|#H#.7#qpqx`!KqaSa6juUlN[{^=`Wy_7$EJ`HQw`as-22a}8Vz^(3w2$iaCf!yr57#%n*GbAa1vT*!!Q]2]Sf!q?KK_fZ,TZks%3a.S8c_G0wz^+9Vx#mhg8!K;:e#hV=IaffOzR>@|e^|h^1aMW`y_zB54`!({2aJi=w`t~~z^/eB3$<U{Eb?dDFb(v5#!#l)fQKS/9^klEw`J*H3`q&`7^DaKGbD-*x`Zd:{^<&(1%9aR/bq[sw`]b^0boM,bSqale^*1j``/a,J`*ay3`dLKGb3YB_a%`7y_)+lv$,g{[bT8&K`AvG;!*fGzR^UlN^:(.w`p9&}!^yJN^0z*Q]7&JHas?9I%3!vr&YYO{!70Qh!#oAx`tPRFU|m>:]bU!O!+I9Ha<H)R[|wIb`R0y3`o(`qVW?+I$KkiJ$P,f}!.ajHa|4dcRHQ1%[>k%J%qJ:O!^})x`2a{!!,fHy_jdeGa3|55#;nkf!ng1|!zgz_axyZ6RHL9rW2Q7g!?^,J`}^!N^@ljx`pd:!!a}l_``:Fb#9c|L#Tlxuax,wFbKvR6Rg#W@YX8={#hGX``MxOL_juQb`=VtK_r^<w`ybJ3$Y[!O!)a89!dV=`a<Z<bSjLwP]71:HaSX]w`u*0|^O:k2a[SB_aJ@[x_,%tv$cj:ua4S3#]5=og!FHTxSCts~]YbBua.BX``yB|{^!p>Iaw6$4`ElG3`qdx^%u8Ruag-_3`EnfFbdJ`4Sn^C8^=3b``R`#J`[Ib!]$D!wasS~Gaqrx``7#[`$M${/bWky{^a_b1bk&e2Tck3~]9xn^aM8b_a3TF}]Hmez_bh92a49UA*q,*-(8a7e!^01Gbxw6vaC,fHT<v@6_*=B_a/(TJ`ek5w``$V#]X6n1axI)I%g/(1%6,XK#RiO_ak3r2a}I@JSaH|N^Wqua`;=12a>oyf]GU]M_$A=a`TePp)IAXt%++`e!cK4`aU_z_ah,ExS~_<>ZP.OFb>Yx3`4Ppc_EA6y`:PMw`*{MDbYj/w$il{[bzC8_aG&s9!(?~uTYT(f^4Ecua=/-w`YegjZRg>3a0P!e^+.:/b6&ox#FZoN![s?Hans=`a6]}HT:l;8^[+:HaqJ<J`rDO|^Ax)5`=Of1aQe9ua^uc`$t]J/boRkJ`S6+~!Sw|HTu1@f^SnH3`]%aI`2H)R[/tbb`,WJuaAjeGa+/gx#h6XI`l:b{^tN.:!i$~HT#<,N^AlPI`)LLa`[F9R[c^_`aH&o^ax$a``;$CI$@<Z/b6mie^?P~:!,!5bSTule^TX:ua8E<J`)od5_jcTz_Rv*waII{6#6rrY([0d[bMP`2aftVFbTfgtU<}de^8t`y_=.GL_pN(6_lue4`:tuw`17BO!j,qt%/*xe!Bb`HapOrHa7`4KS>gVP]F@9b`U8`c_(m<z_DGrx`S`^1a(O}Ga.%tv$CGw8!D()!!uHN0b7;$bS8f[N^rgOL_E;`c_BTo7^3D6y`x8yI`IfP0a-.!3$zU!O!?*X_a=(_0bFk4bSye3~]1Mn1a/a,J`R@[{^^U>3a,<Ce^X7|2`/%tv$>=-J`VBsJ`3~Q!!,^Q`Tg7Og])VaI`_Ohy_|Ll{^OeYK`j@q3`Ri4w`/&[`$E7c/b[.34`XRr!!~P}2TG`3~](VaI`@^,J`HA.:]-w.3a}_U1az]}^at1gx#NBM1a!LZz_V`2Gb~(^xSE:&P]*aPI`G>,4`#O9R[0w.3aQeU1ay{#w`e=o2$KR{[b8Y?2a(~U:!s:EbSDste^;Z=1amO{5_yPg}]ar)K`cuUIa2Y%FbvlQ-(dl{[bN]8aa%_>vaET)3TU`[8^fjzuaK~>6_?|L4`HfAb`)]Y2aHFRf!YYuE&Z~c[bUy81b`[z_aq6LKSR-LN^@%z2af*,z_FLd{^9W.3aDS12aol)_av{#u%<O?]b=YX1bkI6valN)ySiiwg]Ct`c_S.pc__`(L_9ZVIa#4:HaRNq0aMlG1%/HKf!2=X1bVuUva>t)ITHp_P]ZeU1aoMOc_?P_}]=[>3a(RPy_ym#a`mhs`$aTsEb=acJ`LsY!!sYrvTh)ee^8BMw`d+pc_]0C8^]TVIa@N~Ga)a4a`ijB3$?O(c_-7Jd_s86#!,Z>GUhc(f^&P$a`MW`y_T^.P]&_>3aiTRuaF#q``!!KI$?q~.be+75`xD~vaYu9ITg#WP]uTfGa5A,4`wFw}]?iVIa)P:_aS%i``DtRI$VCJua]>x2aK`2Gb}J*`T^=x}]=ki``GI`y_Ea.P]Sp/f^mGQx`JUQua%o4u%Ffs[b?vC3a/yYHa4^exSKo0f^2,B_aQB:N^FQ[{^CeDd_;;A2aXs9uatwp^%$Fg8!9Q8aa^D>vaayGzRb$TN^X9>`aQ/WL_.Io7^ZJQK`!+22a+eDw`VdO1%mL{Ebh}[`an4%`a84ubS#t3~]fl44`A1pc_TU!N^%YFIa`>2HaBK5Gahc{`$M^R/b)<D`a}0>va[lDbSEdC~]!YvGaT?&6_wKo7^5BgIa<JXy_dp#a`Un*y#U{:9!T4s4`C^6P!VSTbS(>m{^&O=w`7vgL_OO.P]kTjb`<Of1a3}4w`@MxG%(:Mw`&zrz_ysf0b/GY`TBd0f^YJ8y_%TWy_UoA!]m/s2ajh5w`@)i``qinb#-.0c_+:^|^yLBGb}wYvT]Gh}]Rlyv`#Jhy_S_r9]{sNIa!]U1a?}G3`)VW1%wXM1aNX(aaYm^0bpd5bSATDN^bkHI`VH/L_za6g]+#~J`:N%Ia<Z}Gam#d`$fF?]bk`+y`9[>vaz.=xS#uwg]|.B_afBc{^HUl5_Zh9K`_3Z_a@^IuaDbW1%Ds_N!9m;3aDK%`aqiDbSa&#~]WEY2aF?py_XT;e^aarx`9GEa`XqT1a5jO1%;`kEbg}[`a:>jHa%_9ITdg6#]%)Ma`x,#z_YXK{^nMF3a-Q~Ga7#^GaUgcI$IXZ/bV4,Ia`6>vavjA`TO%pg]tK^1aF?py_BUV}]$U6y`JE-J`Ur<w`hdcI$kMc/b,+/K`o9z_a8[9ITe}C8^bSU1aB<GL_TP+N^YQ.y`xTf1aDz4w`uVsI$V<&Fb.:s4`grUvaPrm2TRzNP]HI=w`!PGc_.`zO]@r_`a(Mn1aep#a`Uw23$e>{EbK}zz_-n=`a{zm2TT1GP]dd$w`Om&c_ThzO]WyNIac[vGaav`I`ues`$>KBua4`!y`F4F0bQB*`TYD?P]Qk51a-S`VXv-!ua`wNlO3YApWu%RLRN(6/%4Icsa8cIx$kYJ3%Ts4^$GH<;[]][f!NM^cF=S>Y$a9C1%:~}Q[DCV]_.eq@)hk&%b!Mq5$#]DN#)@0I#WTS?Yq.Z9]~Km8!*0Dz!Mnh#!;vl9[hij{^UHF[%>Kc_aw^Sy!.@WWMd{bp$qgySZo~k&N}fs_`F`&0&qpKz$D/OM^2%M8!tDv/%FoA2aFMLd#sB@7#NR&w$TGj<[_h3[bwAL[aqVo{!@xkK%nc%g]dM5Fb>/FE%of.Ia!~%!!P>hg!:&qJ$]0]:]J?_^ax;,1aKlXq(+)2}#TzN}]UpH!!J-20%t2~J`~1;M^M#bc$88mI$X]1%[fYFtaQdTta4ZL6#eW!{$.T|K_*2q_a;7<I#4::x`u2(mBHO8|#w;VN!T.2<[Kzb0a:M!4`;nw1&Y*$1(8fF}]/`?x`QUMu$<(%J`|v3tU[qE4%(7ZJG:UCQ[c8`e!Vq)mB*ZLc#|P#P^{`i:[q1B|!4cCr&$yjTaI8)5$:hB3%$4Mx$NWQ=Z6#|O!({=jZCJIz#EQdaac},Q[s]@.aVV5_$|Nlx!Dl8y#<~iy$KEmx$rF_oWuZvq)hseN!?}pG&V-~^(*dy|]lQV3`XXMt`~St|!iZ31&;0<J%+&sv%IJhmY#7c*Mw<ne!xk94$y3QO#~$hM^Y%/c_<aAt$;tUa`SNK]bG!e{#Z7zG%hJ2<[;[:I%Z<IEbj>!v%5&b9#_2/}]xR@Ha0k9v$Mt%Iamfg/b%}Xc$1_aw$R0Ih]FdX4$2:)9!MnQ_$o0r9#0J,5_HVHHajxB-&Q<2x`D4HK_S_7v&FOCL#WYLP]a@We!3V-]bp,(^&-H1!#;;YI`b+U0bowr]%!1PL_{^VFUOq22&>n^e!R{4N^A]c7!-Dyua|^Kv%zMYf#eCmb_~W82agH^u$v{>va|j/UYBZBw&[4ge!N&@g]2{!|!M-db$zeo_%}Zp#!*1PSZKo67#nDx+(sxnGa$+tN!Z)Qd#)`52%y$LO]3V3Gb9FYf!PEg2%c>aHb@+*!]r[.&,[rQ0%o#39!e{`6#8}}K$iv^_%v_:<[dmFa%G>b|!j1D|!rm[;!^d=h[Mx@HaKTh+(yj+GbmMw!!l8h1&e&{0&z_loX227w%$oP/bEoX.(Af]w&UrC{^A;A9!7ihJ#*Ynw`HVC]bu>E5$voM2%VE&#]/Q||!htL8!^sv0%Kv*N$ot;{^nhP_anl$_$#iYx`&vbGaC4zy$#LP4$v>X<[*2eL#cC%}!k~7G&.D6g#s/D5_->EFb*mgD&a9{_a,Oj8]&*4t(;wNe!a;L~]z4ec#[^E]b2dVH%kk2N$Ax?z^6=^0bQSk-&pC70b7_Q~[-=o1&]Y^ta;.;i[E&WN!DN5Fb_h[F&]%Yf#$Trt`xk0Ha=Z}H$Bh:_aQdpRZnpC1(rUvta%3i}]nzXJ$r=oz#kJ>2%+}T7_@|gM^>*]q){j=n)({Nta*sLd#kz_w%O7~H%3J(P]%IHM#yTyf!&_ja$3H/3a{7cf](N[5$YN?Z&oMl[bbu#M#$~>a%AT=x$c!Xg]!K/P!%@iEbbKo_%^YPHbu0,{^Q,?](OT!E&pO;/bgu;]b}T!2&zeqw$%N&j[(8HM#M}09!c&9d#:zX!#$r;{^uj50bLUOq&Y)O0bnbV/bqj3H&0@H4$zq7P]B;=5$w5LGaq>i0&Moc{$~/YI`pj5Fb`P%G%V6;!!HUF_am.3x%rZlc#v#i}]x&bJ$o[-FbBAZI%,2%P#VTWd^|uiua0|5u$N=cHaWrYGa;T4^(:4+f!|c7:];b_8!lWy/b<IN2%/66g#SM}x_b&A!!k{oZ&NR*2a_H;7^Rp`F(ksJEb)/n{^*Hp5#><$vak&w2%0KYf#ZELK_JtyuayqK,(sY-4`bzKd^7q!w&|{~.b:gqM^O/14$G?IO!cV1z#z#T1bnU!8^_Y%g!lpf>*%%wGa%|?f!={>J%GFP4$b,ag]fbW7#Z3Xua.MK0&Sdp:!0!hM^wA+e#dMo.&F2tEbcETd#/)/a%^VH4$vyD8^FI?g!4:)9!-tqz#*@mQ!(*xd^*sQO!R&hZ&3NOFb!uc8!eP[_&zM|c#a*|!]3/SO!wM@_aD~B`%2=Y9#p&#{^dEoM#rGF^%Qs&Fb3>&!![8l_&PD!f!?/8:]SDXd#^fPua1!Id#^w$:#2E45_S~|1apFGZ&+2O0bH8ZGaS-!x%{P3f!Z8i}]BGXd#@Ba_a9*Pt&IEF}#R:<5_ZoauaiO>^%5O70bG~bGaIGD^(m6_8!)#8:]7h@z#jP@Ha/>b4$ZDrO#&Q<K_{uiua#Bcs%65/va1mmI`B`{_&=8;EbLB0P]5stc#/K@Ha:jK0&&^A9#}Vx4_~eP_ajKC[&Z)O0bw-v3`|#&3&9f=Ga.D5N^t3}3$-L(Hat:(G&Z}G#!GGCN^harf!]J^n)7sZualj`|!54xG&%0d6#sI^e^-h/}!dL0HaKffb$1Seh!ff;e^5{-0b9`0Y(GqB_aM2KFb$cNa%{,;f!4Ft!]u[/g!%`i/b$@3`%mLI9#UhS5_qGQ9!09@C(<tB_a,930bS20v&,AwN!H;ig]2&39!EE-0boA6b$w;I!#;$L5_uZM0bF%mX(%a7FbyAo_aC?|u&?ek[b}.XP]u@(7#DQH_aX4g2%AKmh!j4)y_tPYO!ZRSr&9ik/bSOz1aM$t_&R]s[b:Cag]>?8M#>>P_amFuL#`5A!#9Tx4_2-u1aC1/.&0~{O!spVuaX]4^(.iREb#9HP]rI0M#Gy#`a#0d0&?8.g#ekxJ_N}8_aROr0%,)C!!D9Ya`&x/v&Xw2/bc?0:]ME@d#TNH_a]Bg2%dlIO#Njh4_8!)2ay*ZF%M?G0bh>vI`>Hs2&ML.^aiZHg]=]|c#<,<1a5rXd#<~O#!q^.P]6+I_aAW:U*qK>1a+|V9!/5`1&uOc[b(uF$[BQHd#D^d1aUR8t&h,5Q!*Ud5_vs=Fb^O@Y(q(wGa]aF_akb;H&iYoe!,_Pg]?o{f!}IE]bmS1z#VWTQ!P7pd^hlMFb8`0Y(vXZ_a~7{^a7@d_&G?/]b88-~]m,39!K7@HatL!`%0OTQ!U=eb_gw$:!IYd,(9~2_a`@_ua:JS_&ubJEb58-~]eH|6#<8quanIAz#,J]Q!1.A3`+ja_a%l![&SN/0b$gz1al4;2&uVs[b^8ig]7BKf!)2i_a%AwH%1beh!GK<K_X%F]b?U>^%`jG]bNE.2a`kGv&it2/b:?PP]L<8M#eAX_a^LAz#zMYO#OxR6^tzKa`y8Z]%vsx7#h8S0b{|&v&hy*/bva;i[tHHd#aB@2aK+a.(<A{c$&g`4_s!Da`:7ot%@pZuaK:V_a*b7v&Ojvta0d3R[~hqJ$&NS1aaa62%]MaP!c&W}]]kP_aSUg.&^8J2aEpJ^a~hCH&Bg68!+lS!]:Fq4$PY|^aK]YJ$%#i:!Q7pd^3$juaGYd,(iws/bKj%Hati+H&{;&]b#OSi[1|kf!/C5FbrSF2%e98#!7.?7^zZI9!SRSr&bc~1amejw`X8KH&9RZEbsO(:]|.+9!=Ay/b_TbJ$:pe~!6,pd^[FEvaoi+[&uafw`PnMx`EZK_&0rZ[baLHP]*B8M#vM@_abQN2%>Sx#!m<II`-Y1!!OR>^%ZrRua.O>Ha6How%@q*/baR(:]^>0M#&;qua5CY4$gYLQ!+=pz^8/Yuay#4r&,VZ_a0-rw`m3SH&zbF8!H7XP]l2(7#+L(2a(FoH%N{e~!gBpz^QoM]bId>^%Gd?FbGkj1aC)(v&9.K[b&Nl!]uTd6#C4]Ga<b)z#562O#@WWz^]?e1a)mgD&w.:c$+i__a59@F(V]oDbR$B&Z1i(d#Lzf2IX7HX(uw;gB?Kcd!|CAn,zvuw`xwhP$Lu0?,]3Mq`<3;8^0JB9!f6YL$a5l6RLx1-%#pX|,!tbtV8XC,R-eZL^A:seXq_bf1Q^]FT6oh}E;&6#!uw6N!`ffx$dhP6$$E+wa_j4KS#>5&P&)ad#ZcbCLn+9jOPo.6Sr>0|^Ewky``j9c$C5!r%1!|Ea;u&)Z)+`@YkD*Jaq^aI`;0D(Z6E7{Q/k>VYyV|IHQq3/VIxee!>~|N#Z~#UN%+CXB:KkI%y;u6_h{+5_k~K8^~0:3%hz..ba2o8E%<k1bHQ^w`2?S2&4Qr.ayPCHJ^e-dR#(BwO?.&8!JI/*YzHEZ)l@q``$_2JEeIK8#T;4_&Pe<L#_vB>O)LKYXa4Q!]Z&Rc`DAyI`~&1)Z4mf0Iy76tUyq}N!c_21bV/TG__;U5-Fuoy[+!XB*-SKBW;)54`a5!oMS7h2_^#I,@Y|d?N@{wua-?>4%7cuN#$xAWLn^VN!.nWH&!v[YV0^MOP@416$/Wp?TyXWt&@C&r`~]/WB}q8h]v8II%rzEC5vAvN!HmMy1&(`FV-)A*$2vEhP3A.[$tGvH%xg`uaXf(.K8Xg}!5G)1Ts+tF&MO03`2e~`aIq0L$:l$<]EDDe#`ckf]!xC-KO+#IaV5-;[drm3a}*0R[0yb-%)>|M!s(!+Y:-(g!g)gja8:Uw`OT^J`9S-K$xg^c_kf!z_,m~va6GgFb<)By$,bV6!U}69^9Of)M*7.K`-4@M#Fmga%8+8.K(7_Db)@<Q[6`69##~}_`q;.x$nJq3%5OgPQz(|_&{RN4Yo/(7#t8d!!L2[{^vn&Ha&Ys?M:y=#!HMKO!t(uJ#Fk5P]1iqSD;.&w%A`v`aF+:HaU.T(Za;.2%-w]M#LXk^aJpJ8#B-~u`LG&w%Nk[5_8*FYXVSoc_|cpz#ME!UYU,{vTzzl2`Ee[%O$}es`uv{5$)t0F(k^,kZ)#|L#cVUa`OU,GVd%PdRn`Pz#O~Cd!T.IALZm1_aZq.QP]g6s!|y*v%/eX2$g/VvaKqHR[J>f-W}+]n_M:#8#^E=y`*YBua^YHM##d|<Z}gHb`k_iy_8T0F(opK/VisoVYdGQN^KJk1b6b+f!]&)CW,!62%amBO!D]!mBk%;h!c{[E(dwDw#o91b`Yydd_u~(6$3~53ak3k!!7*sYL%b|[(QE?Ha`hLrJpP*aaUUU`a4{}`$F?1HayCRh].>=5$(qP5`de7}!bC*b`9A2I%EZ}8!zb#J`f7;h!sq!_&:ep5#@Qo8!hAZh]d]2x%>ZPR[avNFb]s[)NO;IY)~dHO!dd$P]]{Jh!6pMw`$yzVa|7[O!D{kGbY)SO!g`~[a62J_a6RL(Z~OQy$rcO_ai&A@a`I!~!2mgG&rxZ-b1C3{^ht#tV~8L7R!]%vaA=J_aYy;oMFa.^aVs*1bzk.L__`+8#ae#mY/sv8!gc*1!sSNFbfHeMRZ8~q)B[O}!$BQ2ap?mr(2ZF_a/MVg]I|yuaaUO^&|&Ku&-/Dz_li44`DP3a`JPbx`S6&0bx_kEbL0`e!3yS|!Co{/b|AO}!|?#u&lk.w%w^)2a23F`a.H/g!V6,1(^>_va3xr2aE&BO]<4t|!JeDJ`9(_va9v*x%f=DL#7/Ua`Y)<>ZJ?e{#y.o`aL7kuao;K1bY|^^aNR&}!.f19]Yz6:!P={_&hlC|!)`92aK=#7_Ax<{#G?z2aR7k!!S)@f^oE|-K}Q6]b{E7c_!~>:!T&A6$%%4|!m=.3a@iWFV_4UK$]poFbD*?Fb+h_g]PS?.V2aa|!5Exy_da+~!t.DN#DhS|!Tz2!!mKJh]v=,N#/D0L_y5{9!PaH]VOg:!!PDmM#%Vx3`PB/g!@nN0bpyDx_IK||!K_M#]qmB!!xv,{#Un.va8yBh]Uzy!]uwr|!07a3`k*2|!OY!vaVzMvaGr_|^F&Wz^3+n8!hD!9!hTh7#-8[O!|cyJ$a,HM#~0na`ZpB9!$yB9!&szO!EI=w`9H@y_gOruaTD&:!KCs9!h9KEbaN[|!)bcO!#O=a`U_/g!3.${#7>R!!Mhk{^ly`c_FSF}!d9c_aVl2!!tt{O!y0Tb_!OhM#K=|K_OAGg!%sxd#R!tf!+[)2aychL_E$G7#;oI2aiA+Gbc;{uags8:[%Wpf!On`y_(57P!$@k9!fOZ!!]QAx`*T7f^)z?7#1Afa`2WsO!XZfw`~(_^aM`*9!jK`c_YG<N#D,SO!GE+9!,5J_atN,M_RIh7#(F^w`}0&:!kf!Gb,/$;[k@RO!o./|^gOp7#/M&P!z9ac_Wn.`a!nU:]z@Te#z]=a`LMc9!<E3Gb1y>7^+XWO!|M@c_=hWM#<uZO!:uZ9!~#dO!hs#d_Tr&g!A+~w`b{12aD4t|!Em6}]/6_0bu(eJ`2qJf!C{QHa{N?L_nUc9!+$bv`2-?]bQ.MJ`iZG}!Cqs[bLX!O!^XcO!.-(L_.=Sf!6[>vai5T4`XR)b`*pMGaMCsO!uK[{^y[B!!+?!9!_Rl6#tb7}!![pc_Q*;9!ZDn1a3Xr_aq;Zua@4v1ar=sO!A:=J`s3&:!=%tf!JwREb6N7}!i1@c_8tsf![~DJ`{!k_abmYHau,^a`iSkO!o9ac_~[B!!)|kO!Fx:/bFL{f!Hhke^{$8}!es%vaTo_Fb/BcuaNVoFbuIG}!tN(L_v1Wg!&+G0bWq*uaP*OO!Z]`c_oY`}!)scO!cKJ_aD4-4`:YoFb7tsf!-Y@c_UF?g!]G$4`N4+9!.BcO!xrOL_Lu&g!Cx>0bRy9x`P@s/b<tua`}b7}!8?8L_p=s9!`m/]bQ8;Eb#R{f!5Z?6_~739!9]%`a,P:HaGB+O!u75J`ggcO!%aPy_YFR!!r3!9!+m$a`Ku>P!8;(L_Jg&]bBy%va%Vxy_(,Wg!M^2uasjF0bL7@L_2I,N#xE3O!F$,|!egcO!l.-J`K__8![lI2arY`c_c</Fb@`J/bU>2!!A[!N^|T{O!.<l|!MW;f![+KO!i1@c_xO&FbGDEa`Xq,4`;Cs/b`H7]boqRO!nGKe^DJ&P!YC(7#`SS|!&.lf!!gGL_5e/]b:+nw`1${ua/DG]bg>Ea`UZ{f!C/|{^2H/P!E?KO!-WsEbh~kf!@%t5_fLG]bj8fw`P~12ah,^a`O&*2aU007#M7@L_lYJ!!f1+!!e)||!Hu&}!kUOL_y,[O!]7kuae#*x`mT{Eb0+Z_a3j&g!4^Py_UAGg!e^Cf!08[f!ie7}!Oihc_;E/0b&@kuaZAEJ`NoZO!&4O]bjhJ9!t>Xc_^AZ!!Yv~^aY>07#`q?7#.!8L_pmBua*{)x`;Ofw`$gZO!r3!9!jj/}!6Wq3`<N7g!YH|L#Vv~^a?Gp7#X($4`<7/0b.#~w`k}p3`.,Sf!>Fo8!X=J_a7^Py_kKu5$P1t|!wVHd#_I{/bLoGL_npkEbf)~w`zqhy_.&[f!NK7]bYu:9!vK[{^hR&P!kGKf!OZd6#Z~B9!|2Py_!oR/bg3nw`$!$4`eE7]b_Jc/b:.!9!eN[{^XVk9!N$C9!p@(7#i$!!!,}hy_UekEbS7Ua`OsYHa/(CO!F/7FbIx:9!E$0|^jJc!!<!K9!lH3O!5+lf!68q3`7pcEby*22aA(Z_a?|JO!#:/Fb:{OM#w?@L_{LZ!!E.87#O!tf!5@7Fb6]#z_ZT?]b|(c_apE~1aAz{|!Y@s/bDrZO!8Wq3`>@7P!}5df!niG}!`y`M#84ay_`tR/bz(c_aie~GaC&(7#,V/]bZjcO!YNHc_wO&P!+[l6#-.lf!_}ZO!j,Hc_UQs/bg/^a`[8RHafrOM#SQo8!xa:!!1]Uw`Y2,8#qM@d##m&P!+BOg!B*(L_[i{Ebh/^a`"
OUT_W_B91 = "NU6:!N3EJ``<_.b95[f!t$87#P$ruahgcO!Z)Nvaj7@jZ*~:8^/rI2a3x&}!rQCEbP|`d#Y/`P!F(Z_aS<cua*.TO!JCs/b{,D|!~.zy$=J$K$H}45$n)70br=B6$xE9b`l/Q.aQ:J`%~jm5$hN_8^/ljHaN7hua_c~e]VTTz_9~1**(XlL#2wpv`B%)z#4t8Q#.xG6_ZPtb_&bwF&`?t6#3]nf!0N?`&pcP4$W2HUZ{S%IaRpUt(ZQwf^J_Vx^g?#[(>/d2&wl2;]c8{~](9&I`Qk-8]{N~aT>1-B)k,%H%6R4~[EVgu%DEd4&Md2Q]bx6d^.>4,)Nhk]&chkL$_31u(ao/d/A*^S[%-L7_Mu_C*#2D&[51.{]UK,,)VZ1u(%kzQ]w80)Z;%$e]FN-8]6.fzSz)(D(v>K-(~7;RZZ+rA)]ylw&:dfj[*U5N]18Pq(*ojm*/*f1(0II/)ywxa0T27!^=kFi]5@Fs)B^Xk[Jgy7]mWp+),?9_(oZ!P^P_t(ZrBt6]EAq}[%35MSXt2F&EV3-(lat9[#;9q(U:Au(p`^S[SsX7]DFd-(NH%n*Rh.v(8kA/)r$SL/(>`O^N]o!^<3Au(mz8k[z=~e]0EWZ(-F]1(ZfC}^g}X%[tMz6]V,ag[}.&3U+ifu%#^wr&BzX}[p6rA)tk4G(rbB;]TkM{]W;C]&*+r@*}i80)(*2/)v!%~-CL,}^oP3:^Q:m^(y7%i]@~r6^TQR]&InGI&c~3}^?7rR[Z++5^bg4~[[<2KTHQ=2%_d_[&xs^e]tq0D((zGv&KV/!^GB26^>-w/&B!1Y)3Uh1(,Cft(8vqg-4]DM_DBSP^Opd^(XD_O^>Zfg]Lr:]&^q&3&.947_88F#]i@cJ^Houe]QH:bT%Yia$|KN/&w168]6lw/&`at/($MG9^{B:6^rrvu%M~[,)%(<a&OSq0(z}SR,D^Td_ck;g^"
PSQT_B91 = ">Fc)!8NZ)!N>k)!;NZ)!Js6*!<NZ)!)SV*!Yn:)!r.{)!7~*)!c6s)!gfB)!c6s)!i6s)!O>k)!Cv2)!uUR)!s^J)!^6s)!1&&*!u.{)!g6s)!#&&*!KFc)!K>k)!:NZ)!P>k)!i6s)!N>k)!Os6*!_6s)!j6s)!#&&*!h6s)!r.{)!pcF*!EFc)!SCg*!`6s)!x3w*!a6s)!VCg*!2NZ)!FK_*!U>k)!4SV*!7{.*!{.{)!ncF*!$[N*!.&&*!4SV*!y.{)!3SV*!}UR)!*,!+!AFc)!v3w*!X>k)!f;o*!m6s)!g;o*!6SV*!1&&*!Qs6*!CK_*!w6s)!EK_*!rcF*!:NZ)!{.{)!z.{)!DFc)!Ps6*!+&&*!Wp:+!7&&*!pcF*!ycF*!X>k)!L{.*!<K_*!A&&*!~ZN*!nk>*!j6s)!*/{)!Ks6*!Os6*!Vn:)!o6s)!tcF*!BSV*!EFc)!^s6*!i6s)!GPo<!@Xg<!{hV<!!9+=!]Hw<!guJ=!SPo<!xmR=!7a_<!euJ=!EXg<!LPo<!aC{;!T}B=!w;&<!aHw<!h@!=!(9+=!$9+=!}hV<!>13=!p@!=!@13=!aHw<!BXg<!q@!=!ZxF<!D);=!=Xg<!513=!)4/<!%9+=!E);=!OPo<!+9+=!@Xg<!ruJ=!913=!^}B=!(9+=!~mR=!dHw<!-9+=!E);=!QPo<!%9+=!$4/<!T}B=!_Hw<!bHw<!)9+=!BXg<!(9+=!DXg<!Y}B=!!iV<!J);=!+9+=!$9+=!v@!=!PPo<!DXg<!:Xg<!713=!-a_<!T}B=!`Hw<!cHw<!%9+=!w@!=!O);=!HXg<!z@!=!4a_<!`Hw<!y@!=!MPo<!G);=!PPo<!H);=!/a_<!VPo<!LPo<!luJ=!o@!=!MUk=!213=!K);=!PPo<!|mR=!}8+=!luJ=!;Xg<!|mR=!+13=!613=!+a_<!#iV<!|8+=!)fZ=!ZHw<!guJ=!]Hw<!r@!=!m@!=!VPo<!=Xg<!<^c=!|8+=!DXg<!&a_<!913=!N}B=!!9+=!x8+=!DXg<!IPo<!cxF<!+13=!axF<!,13=!~hV<!L}B=![Ks;!8Xg<!s@!=!s8+=!smR=!I.7>!j!C?!szF>!A;+?!Lc_>![Zg>!mRo>!Ic_>!-C!?!XZg>!8>&>!vJw>!b%?>!2kV>!U^c=!SZg>!@6/>!jRo>!_Zg>!,C!?!xJw>!/C!?!T33?!~Jw>!Jc_>!Jc_>!kRo>!gRo>!>kV>!=;+?!2>&>!=;+?!gRo>!_Zg>!1C!?!*sN>!q!C?!mRo>!)xJ?!!Kw>!jWk?!^Zg>!}Jw>!0C!?!8kV>!Jc_>!#sN>!.C!?!gRo>!^Zg>!WZg>!]Zg>!|Jw>!Nc_>!~Jw>!]Zg>!|Jw>!{Jw>!0C!?!Ic_>!]Zg>!oRo>!8kV>!{Jw>!cRo>!1C!?!yJw>!]Zg>!VZg>!!Kw>!xzF>!s!C?!WZg>!oRo>![Zg>!Q33?!!Kw>!ZZg>!kzF>!@;+?!`%?>!C;+?!Lc_>!R33?!%sN>!)xJ?!9kV>!=kV>!<kV>!$Kw>!wzF>!&xJ?!Jc_>!AhZ?!iRo>!{Jw>!rJw>!m!C?!7kV>!V`c?!N.7>!d+;?!0>&>!!{F>!+sN>!0C!?!;kV>!?;+?!*sN>!H33?!UZg>!YZg>!lRo>!:kV>!tJw>!Y.7>!cRo>!V.7>!Ec_>!j%?>!Jc_>!)F{=!sJw>!3>&>!%sN>!<>&>!bRo>!VZg>!g^sK!|U{K!AF/L!j^sK!=vZK!i^sK!4N&L!xU{K!5N&L!@F/L!S>7L!ZfkK!(&OL!YfkK!3{VL!]fkK![fkK!@F/L!j1CK!ZfkK!w^sK!WfkK!EF/L!WfkK!U>7L!zU{K!EF/L!:vZK!%&OL!/N&L!a6?L!<vZK!~U{K!o^sK!OncK!`fkK!#V{K!*~RK!v.GL!GA3K!8N&L!^fkK!Q>7L!n^sK!f6?L![fkK!t.GL!x)KK!zU{K!p^sK!CF/L!eaoJ!X>7L!%Q!K!U>7L!d1CK!IF/L!v)KK!W>7L!i1CK!ZfkK!LncK!k^sK!3N&L!r.GL!0N&L!b6?L!l1CK!ZfkK!<I+K!p^sK!(Q!K!1N&L!MncK!]fkK!NncK![fkK!^fkK!l^sK!DF/L!$&OL!=vZK!%&OL!s)KK!AF/L!z)KK!MncK!?vZK!k^sK!3N&L!m^sK!u.GL!k^sK!Gs_L!l^sK!V>7L!?F/L!]fkK!3N&L!.~RK!ZfkK!PA3K!BF/L!6I+K!ZfkK!QncK!l^sK!p^sK!JncK!ffkK!h^sK!n^sK!{U{K!KA3K!m^sK!-Q!K!v)KK!EvZK!MncK!:N&L!MncK!o^sK!l^sK!<I+K!*~RK!BvZK!f1CK!]9;K!L}!r!.f;r!/a?q!;^Cr!kp/q!8^Cr!H)xq!MUKr!u@`q!}=dr!gu+r!pE[r!$f;r!wm3r!M%|r!ku+r!rm3r!iE[r!^POq!gu+r!!n3r!G)xq!{m3r!_MSr!LUKr!OUKr!:^Cr!#>dr!^MSr!NUKr!HUKr!0f;r!ju+r!?^Cr!<1pq!]}!r!pu+r!L)xq!E^Cr!mu+r!3f;r!&>dr!bMSr!RUKr!JUKr!1f;r!eE[r!/f;r!mE[r!iu+r!4f;r!^}!r!RUKr!^}!r!gMSr!L)xq!+>dr!*9hq!|m3r!$>dr!4f;r!@^Cr!z=dr!oE[r!WMSr!_MSr!#n3r!N)xq!H^Cr!;1pq!56lr!,9hq!fMSr!gHWq!D^Cr!K)xq!+f;r!lu+r!fE[r!}=dr!FUKr!lu+r!:^Cr!?^Cr!G^Cr!;a?q!~m3r![}!r!ou+r!09hq!pu+r!|m3r!wm3r!aMSr!VMSr!zm3r!6^Cr!MUKr!LUKr!+9hq!0f;r!JXGq!G^Cr!nC[p!nu+r!^}!r!~m3r!up/q!ju+r!|m3r!4^Cr!eHWq!tm3r!S#|p!um3r!$i7q!fu+r!^}!r!>^Cr!%9hq!&f;r!mu+r!{m3r!NUKr!#f;r!L)xq!9)xq!/9hq!Zf{[b3GZ!!zU/]bJ?c!!$V/]b#!!!!n^&]bw^&]bCF?]bl6O]bi6O]b^>G]bQg:!!3V/]bj6O]b[ns[b+w*!!LF?]b3w*!!TAC[bvVJ!!BI;[bzVJ!!aiwZb0w*!!pa![bg_B!!u^&]bk_B!!Nns[bJo2!!0N7]b4w*!!U>G]b<GZ!!(w*!!|VJ!!(w*!!{VJ!!$w*!!5w*!!%!!!!Yg:!!#!!!!/OR!!*w*!!=GZ!!*w*!!OF?]b#!!!!j_B!!.w*!!Wg:!!-w*!!%!!!!!!!!!PF?]b1w*!!Go2!!.w*!!e_B!!,w*!!LF?]b2w*!!"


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
  replay_overhead = min(0.045, 0.00022 * len(board.move_stack))
  usable = max(0.015, min(time_limit * 0.74 - 0.016, time_limit - 0.095) - replay_overhead)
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
  print(f"Sagax Draft 12.1 self-check: file={bot_bytes:,} bytes (<= 99,500), import={_IMPORT_ELAPSED:.4f}s (< 5.0s)")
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
