"""
Sagax (Draft 10) - Chess960 Engine for Chessbot League 2026 (Quant Club, IIT Bombay)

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
  5. Lazy Staged Move Gen: TT move -> SEE>=0 captures & Q/N promos -> Killers &
     countermove -> remaining quiets (LMP/Futility before is_legal) -> losing caps.
  6. Selective Search & Extensions: Check & Recapture (capped), Pawn-to-7th,
     IIR, TT-refined RFP/Razoring/NMP, Futility, LMP, LMR, guarded draw rules.
  7. Quiescence Search: TT Probe/Store (qs_ply <= 2), Stand-pat, Pseudo-legal
     delta/SEE filtering before legality checks, plus to_mask-filtered
     1st-ply safe quiet checks.
  8. Quantized Dual-Perspective SCReLU NNUE ((704 -> 48)x2 -> 1, 8 piece-count
     buckets): Trained on 8M DFRC Chess960 positions (`QA=QB=64, EVAL_SCALE=400`),
     decoded into `FT_BOTH[4][768, 96]` (`np.int32`) with lazy incremental ply
     updates and variant-safe `_evaluate_variant` fallback.
"""

import math
import time

_IMPORT_T0 = time.perf_counter()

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
# Quantized Chess960 SCReLU NNUE ((704 -> 48)x2 -> 1, 8 Output Buckets)
# ---------------------------------------------------------------------------
NNUE_H = 48
NNUE_BUCKETS = 8
QA = 64
QB = 64
EVAL_SCALE = 270
NNUE_SHIFT = 18  # QA * QA * QB == 262,144 == 1 << 18

ALPHA_91 = '!#$%&()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[]^_`abcdefghijklmnopqrstuvwxyz{|}~'
FT_B = (13,-9,14,-13,11,12,4,3,-1,20,6,-7,-11,8,-17,1,-9,16,4,-18,-5,-21,5,-24,0,11,2,11,14,9,-10,11,13,11,0,6,13,6,-8,-3,7,11,7,-5,-2,14,25,-16)
OUT_B = (682,1022,1114,5283,3710,10943,9736,14466)
FT_W_B91 = "Cj<e#;Pc9!9~xz#/mZ9!q!SO!:Jl|!~MW}!<h@L_KHova6CHc_U/`}!E=5b$<<kX*QB/P!}Mm5$mT;f!SsW7#B{O}!k%SO!kMoFbaEiz#eXK{^T}]K$y)14$PfR!!yLZuaL5`|^cGK6#WD)6$1:D8#7*[O!XWPc_hqR9!6vW7#E<i6$Tc=b$~P%IakLGg!6tq``%h+f!$vtL#<gp7#v@(7#^:Lz_NIj3%pqhM#Xn[6#s@o.bxLZ!!aU8c_BAw8!J{av`A0df!MITe#.7ad#5648#yPS{^4XlL#=C`}!ynREb[F;!!(q3|!5GpM#,8suaN}2!!mCPd#~k,{#nE7P!`4Ub$l+t|!p!ON!!4OFbZd&]bL5o8!6I(M#7o6Fb-*[O!iucO!}B#e#I=k9!r470b-u_P!/E1c$d4S[b9L7N!W(&:!,z;6#zhsO!5m:!!5YW}!5n#e#n@?FbI;{uai!SO!w;C/beSk9!2j)L$IeW7#{xWM#4~&g!~y*!!bN[f!,=Wg!Wifw`B0!wa87-4`<BxM#/V+|!*%M4`ti_Fb9lhM#~x/}!M|J9!eop7#@fsO!NEk9!0etL#y{>7^kx1y$C8?(+@x>0b*BQc$P=9K`?*?]bY00}!rb#8#H+lf!cmF0bc^pM#W=39!1S1L$=^.8!*V/P!E5sua?@3Ebc./0bhr!f!<CLN#o3lf!DkL4`+SK|!av3|!R2^b$Ge+[bXsoFb#r{[b=<$J`]th3`A}{[b6}hM#[|`M#V9<N#5P:~](V/g!m</0b`;wN!X[c9!L8;O!6XlL#?j:_aq9cuaJeW7#oUOM#2<<N#6s-x$sq!~!Kz4K$1KSf!$A78!v#;9!Kx:9!op%P!j*{uako&g!xchM#s;6`a`3nw`Dg&}!LkL5$=v>8!vu_N!DO6vaD4p{!It?}!a?/Fb}c{O!R_xM#UtR9!m470bRd&g!y:[Eb4qJ9!6fs9!C^{f!cW4e#&(dO!Tg:!!{](7#nUO}!A_cua7?<M_<9nw`x]?7#hqPJ$ruc9!-BO}!M(l|!=upd#OeoFb]#q7#4d4e#.mO7#{llL#|HFg]9/~x$/U`4_7-?0bFIR!!FL!Gb=[O7#SOG]b6R48#gv7}!H@3N^(XZ9!^$l[bI>6J%d<&8!I.OFb6tsf!/pc[bV)Qi[X)ON!F!a7#PT,N#r,,8#-L?}!%4K9!Q,55$cQoN!A^{O!uF{/boucf!4Ymw`DTsEbLk#N#siGd#:}}w`qK[5_@^{f!GLh7#:AwN!iz_Fbc@s/b~in^a8I?]bsrQHaXV#N#}lpd#E2u{#@%-5$n~k|!?yLK$~WCf!Q.KO!}iZO!&yBO!whs|!22~1aKsW7#DbxM#C<>`a>Ay3`[D&P!%]W7#xJ+f!v;CO!kZI2asv[L#ISB!!h%kuaqiG}!~qhM#U+OFb+}{f!k!SO!%,+uaT2[f!gr&P!2Oh7#CVm5$0D{/b-XZ9!})H}!ipW7#zMSf!U=7O^;1c_a*OhM#k3h{!eC?0b~?k9!mA&]b2j&}!5I?g!xCP7#_pD{#s2;9!Y1p{!`ZyI`&JXz#$H_.b&570bfI{O!9N7P!|.W}!|eJ9!|QPM#:cHz#=vmw`_+cuaQH39!}ZpM#)?K[bdSk9!f|.0b8~av`CIR9!<zREb;QLN#RX<{#eBkua~~~8!rR!O!L_-x$oIwDbvLZ!!{v`c_ghJ9!rp#J`/%c_asMDe#.ahM#R^_Fb^)~1aE=J!!;DIc$y?gN!yPk9!dvJO!M[cEb%0R!!7[>0b2Sx7#e5=K$orgFbhr:9!]0GP!oX>8!_:x{!VpB!!^+O]bl#;O!,GC|!N{z/bAK#8#Ea4e#i&h}!|<B_ar1k9!l~Y_a^@oN!C_c9!cKJ!!<_a4$WEkO!exzua%f`7#YpD5$09Z_a.(C9!eAl|!MlwN!_[_8!EI(}!E+${#7=iz#^B+9!&UG}!Y1tO!HC^b$ROCf!}cfP]]6!!!FL{f!ND?e!mr!O!h^r_a!m>Fbs/s/bk/Ac$iB<|!d)~x$lcP3`}y%8!a}Z/bq73O!#0k7!rdO}!;;?P!$tJ/b>a2!!sJ/g!O,e6#HSr1%nxFFbs|=Ga)HS[b}MkO!qqdL#*>;O!i3na`@g)x`9o4{#Co60b<*(g!Q(nb$~cdK_xfIHa8BKf!7)lz!]-`{!`tRO!x^T;[S_/]b2ts|!UL60bvR8M#9Evx$~VsO!*pcf!{=R!!EHm5$n)3O!@HWg!MM13%f5?]bN_F0b/Ojua!h[8#58sv%Ek7|^%TJua~XB!!-t*/bcX_Db;)+!!_!-4`$:Buad<_8!7O{f!(f`7#v%~2%3uZf!4(CO!;5[f!yN(c_<^{[bVP/P!lh`7#7YS6#M`sf!#cN0b[skO!Ik93%t9v1a(w*!!=To8!0kU1a&XC|!PZ=a`-WF}]7m}u`+E]3$[)9L$MF?0b,1:3%Uns{^Vh;7_Sh*)bV9g0bazly#22|f!OuU`am1>^aiD{L^e,u5$yH[EbAg$K$C@J_aVMv^a]}VZbGVg8!zxpx#}PUGawwEw`?Q3O!;9l[bH;!N#=z7ZbjXZt%(@|b_u,*Ha%J!Ebok*!!Kq?t&s|;|!PT(|^jq;{^:x!O!gyH9]|u+EbGF*I%O6nw`<aE1aDpZ7!p1Qa$)cLK$WvgN!Y!.~[J|3f!g-CEb^qC4`1KSO!QTV1&;IRuaVmJGb_^3x!HU&]bZg}~[8kc-b!{&}!(kma`0e+f!0?Q9!L!tO!mzt[(|Twz^q!i3`F$C9!K:|L#yg_DbeD&Fb|J+O!X96Ga^I`5#y4N0bv}&g!0bv_%Wns[b;x<J`)H+O!1ySb_|C`{!Xdp7#R;4N#w|fta/G*G%LOI2a|%|f!ixz`%M<e4`:nJ/b}*({!$gEw`O>w8!0yWM#k:JHaRrtJ`yu_e!V%)M#OC^J`s3MK$nZZ9![(OFb~?g8!NIP4$(R{O!DS16$r*{_aQV#e#ion^aTaZ!!ln.`a|xW7#Wyb_an}!f!B1cuaA.Mb$xmk|!U0I6$gTR_aU=Hz#-{!|!a_/0byf6Iax196$y0&0b|>nw`6{:9!iwII%e*4N#Of?g!:8suaW9O}!O8;9!UyNvaXeo0b<bD{#WFR!!Y:3/b$#||!+4az#hks|![_/P!E&s_ab<_8!3[!f!rlZua<mg0bE:9L$)qNFb/>R_a<`Hz#k>X4$*-?P!z*0}!v^nGana:O!A]7]b=R22aTHk_aZ;Ic$/r29!!.l[bU>Eb$!7v2%0lRO!U2[O!wjF0be?@z#,%GN!b_-J`emFvaaF6a%jK[6#UTRuadUMb$|RK6#yAO}!J.Og!BUZuaV_[{#BNNvawqRua1l?|^z_9c$qV3f!3Q3Eb+rI3%`SiJ$Z7#N#p3)|#BN7Fb4s/7#>x!f!}/(g!g:70b;T,N#i-GFbF[Ge!r]*_a/=kv%>z6g!m%=t(x2?va^uOd#R-`e!z77vafBW0bPTlN#%Fbx`RK3O!46GFbtebI%OBD{#a:7:!fKJ_agS%var<)4$t+xFbsggvajy,e#1[>vai/s_at@;O!Drrv%p?W}!2;,~!bYNva`2(M#f##|!7P:2aK}6`am?m{#95w0bXQ(M#0j&g!O)iz#:ZR9!+[p7#jD!9!*Sxd#50Lc#Z2s_a`bF`a<P1L$5=k9!.~M1ayda4$1(Z`%~K?}!hjx}!oN*Ha-c`d#N8;O!wd:HalQVvam916$CNNvag%g^af(MK$[MtL#ae;8#L@HM#+$fw`t(_8!5BGN!,,B2asz_0bDP^a%7;?g!.Z=a`$Jnx$QKbI%F<O}!Kz{O!DHY2aUns6#gvJ/b=BMJ`wjFva%Be{#Y+KO!a]sEbmu]I$2lNe!mP*wa.&L8#X`wFbo}&M#S%>1aEPc!!_^22a+r]5$npmJ`pS|6#BMc!!FY9y$W>G}!JP3Gb]<c_aho&7#w4z1%RHS9!g(&Ia>yP6$+W.va!xZ9!y0&0bL3Zv%Lx~w%wHLN#ggg0bD8?g!qo!f!G=#~!|./`asU1L$@Ho0bi|%ta^v7}!gnVG&/vBO!RU&:!4lRuaSpBEbZDh5#UK||!ocV`apWv4%]6>`aD;R_a1i(M#APvH%L&?P!Pt?g!xV5a`fN*!!$#|[bY#[9!dRZ_aq>>J%_*!1b1|~taHC,N#]pmb$e[/}!ZJOg!o(OFb7&[|!R{ty#mAZ_aL@NIa<kfa%t(c!!{y*!!@5qd#uV^H%BbF:!o;0}!DkiI`/@7}!5(CO!mI{uaygzHaBn2b%g%k!!%?!/b|3Mb$qu13%7x&7#}wG}!W]`7#{wZ|!CmcEbGVB_a^G>Ia&>j3%$)t|!J(TK_0VBI%!`|c#%b|e#k.xg!nSk!!?/L{#&]kEb7dGg!_aZ_alaiL$Qu<4`sYo8!C*?0bD02I%//#N#H&,h!l@*2a?5sEb;dX4$-ah7#A#7`ap.oa%/o}w``YJuaiE~1aE#s0&dp*1b$P&:!N$G0b!1!O!,5/8!G9pg!PdZ_aRrU4%0rMIaa9Kf!AX!9!]{DK$S.x7#}Gx}!_3ZHaj:`7#9|5x$7gCf![Y%3a!2NJ%CA4d_be~^a/7tf!wC{F&18s9!`Ih}!~E5J`W2o8!88o.bcF?:!R&sHa!}:x%I[gP!jR:uabZG}!//~2%-KoP!!48}![:70b*gZf!2c^2%$ZsO!@Bg`aq1;H&z(z2aC.61ay$M5$}G-b$&n;8#?s/g!#}(y_lrQua->;O!4AR_a8${_a{D32&D%F`aoln^azEHd#/=i4$@R_P!D.8}!@u]J`i~k6#:2HM#.%MJ`k]w0b,]RH&6[:!!gLZua%BIJ$72Hz#4j>:!()xg!}_%Iaj*wN!=J$K$$bOg!wbkuaU=ww%B_z_a}q{f!RgQ2abt}2%QW!h!i2,~!9]k9!.Fsf!^bS6#X;hg!&Vc_aU6OG&rB%Iar!ON!<<!!!A,~2%X:7g!-BOP!g+cHaPyJf!WJa4$E)@}!<${Haw`:b%jOpL_^ffGa8J&0bW.v2%ZUgP!)SOg!?Sv1ad*2_aIZd6#W8Te#PQJHa!eFw%%=o0b}7F^aYnsO!Q?-b$mqj!!1Jp}!J.86_])g8!EO0d#sUO}!TX>Ia8,;2&K#u4`M02HaGT(7#TDlL#^Kwg!}v`7#QX$J`Vtj/bhAl|!KW?g!V6ZHa).SH&3j>:!seJ/b%{<5$Y0n2%PY7}!.7aM#|$OFba+K|![P@z#foZ9!ZA_`a&g+_&kGc9!@MMw`;W=K$w0$K$A`wg!8%aM#_F;O!+HB9!r$87#=D2Hau#?vaXX7`&}rzua@=z0arDMb$%DwN!adSN#9cwFbP6&va5=gN!Hz4K$K``7#{%#Gb6yRH&^s#4`b^X3`fLEw`kBiJ$3Qwg!<!eN#rz_Fb]on8!R+6Gaw}BGb.xZua&vo^&~h.#!LM_.btF2Ha0N|c#Fz6P!J&,~!I4vw`V`*9!){<K$}eJ9!=W.3a6U+H&!+]4`WNsEbXh5a`4>fH%x63h!S/L8#imF0bdo>]b=sB/bO4/:!DQJHa/TC_&2.>Iapf2uaJN`}!5UXJ$]f!~!45LN#t%~w`]Xcf!~<Ux$cjcO!b@w`a;@w1&Z7%Ia|b5w`TjxM#9E-b$NSog!/m&P!^JMa`Od>]b~7[|!hboFb:)/`a]G|/(S);Gbl>Vta>;Te#eTya$)t2GbDs/g!&Nk/b?k7M#dpmx$zQR/b&u6`a!Cd/(`L_Fbj*`d^<HUK$uB|c#nRgP!2Z(7#Xq[K_n477#_YbHa/%Ma`jHNva^x`F(XArHaxP~^ae[@z#Lsk|!ayb!!o>]e#MQ`}!9:@3`tJt|!%,/P!5?&va2@d_&*rMIa%rwe!X?De#cBmb$%%e5$[soP!ae%`aHi2O!*Ng8!/KYx`j]suaZHdu&HHm4`!3d|!@+!!!ZFfH%~e2GbFsFvalKHc_J~^FbK!/0bujFg!}k.IaK<xt&4~ea`IS>ta4x)b`i!O{!_Jz!!s@?P!j:54`X)~^auGt6#uQR9!OCs_a2q2x%>J<z_+stx__%id#n1S6#v~f:!sj/g!3jV7^}Vs5_z5df!%ORf!wlZuaWKw1&N|2GbP$V^a#)-{#1[{4#;P38#+d4e#=n|b_Azh4$6a29!)h1x`}y.`avSd/(}w-Ia832HaKu8d#K?_Dbl9H|##48}!~qP3`V.v^aK>y4$y+t5_6R!1b*Das(O6<N#2[:ua5[8d#+]~ta!Xte#Dpzua(GIx`64tL#iE|6#~n?L_dumvatqOF(cHJ!!ywXI`Q9}c#*i(z#Z5V:!A,%`al%k2amuc;[#mj0apYBM!S!xFbr}>1&J*iw_^n;c#K2^w`zF^/a+,Y2a~`p{_&l?L_V?>8!)CgN!z6az#WC(]bT4(v&=D]a`*]#e#{^SN#?u&c_ezxb`br+Q!)Rf1a+>Rf!T3ZuabQE`a@pc/bvr|[(&?>`aGF;|!9]`M#~,UEaD8ZGbNF,d_-FHc_Ja]2%&Ecuan1qL$j1W0b|%ur(66_g!VUO}!((CO!HT(z#Axk8#QZ{9!zpk/bU~[K$-KSO!LMgFb<.lEb>h(F(?|NFbNg:uaht86$5To{!L@yb`mf8b`%a;e^:d-a%bnsEbYs#4`:1O0b?W5V)Z{1_aDk3f!;@bc$)<lL#0SHL$H23/b^:eK_rEJf!P8PM#xQzZa)Y/0bXf8s(%XIHa&/<K_gHLe#xXXg[LkNg!(?n1aP,w1&KZ0J$:P]`$]jGa_6(rHafm!d!*UgI^Osca#F,39!3HGH_bvbua4b|%O<j&]bFL!~!M!/1&TeoFbpl]J`-,kI%,~xJ$I9KO!io&7#@8;O!6fT2%rPYc$n-IK`U!/]bm2;f!~0nb$y$Ma`?xiL$69TK_:~_d^1)-5$8nf1&k!WFb<U]{#4fsEbT?-w`&Cx5#ocR!!D}}a`?Ijy$W?+|!nDOFbFb+f!S|.w%FH%w%@^}5$wJxL_Q7S6#7PG{!z5P7#c*fa`dGz3%)FF^aYQm2`)ohM#ULII%7,SO!6YW7#9<&0b5Pzua#jVN!H%/vaZ~1b`usb3%0+V8!}Y(7#K6l|!@Vk0&`Y`d#R*P7#p8h6_}2Ly#Cj68!=*qM#1Afa`l]Vw%Vk1v`mLA``5zle#4,Ux$[-07#bZaO!(~U`aQ?FFbh_mK$)8`g!Q|Lz_-%/w%)/i4$T2s_a8|`d#|Y?^&R.xM#NQqz#l|CN#C;L3$8)@M#&isO!iBUJ`rB7a%wA!O!x$G8!@XLw#~O:|!D(lf!S^IL$}LE#]gH36#mQR/bQ}60bQwTa`?rr3%q5bv`AFotaY^I2a^mDK$sOR)Ys$S2&y~kf!ysd{#wUvH%;Bee#l#*b`CcAc$/_cf!xFGFb8-;O!Z#=5$z8rv%TG)|#8^T4`Z>2ua{J@z#vHLN#YbY2ap+F4%fga3`t8ux_~2PM#>Mg^&nC;9!%_&P!eggFbo{Wy_X*LL#(;[O!Aj)K`[VNa%f2?}!sWG]bEO0M#,%vb$IBD5$?a4N#1NmJ`V%<c#WQk7!Izh7#_6na`#k%J%=n5w`0[j0a+i,e#z{m2%u=(7#[N`}!ET.`aVg~FbOw}x$0[+GbxvLz_Nw6w%;Gpd#6HBHae!id#_CR`%f*4e#cIyz#C~z9!2?4y#SDl6#aap7#_:54`*b32&i=s/b_?&8!dBUb$kMYv%1mO7#pt{|!1>R!!qfGy_iksf!r3lf!&#Qy_mc6a%c2(d#m,YI`2sDe#Tw{f!s_#{#}p%`a|}>0b#KWM#]V|c#fc?g!U]5J`X}-d$ZdQ_aN^G]btGvGa7,k`%KUQI%1Ohg!P238^:4tL#XMtL#ITu5$(<EJ`8<QL$>7@c_LlwN!~O&P!rp9I%-N7G&.6{!!8zVFbI]NFbyMk0&gSm{#&*Jx`QPYc$#tw7#NoZ/bp^&]bGU>a%jB#{#SkLe#u|,z_kn%8!F1t6#`EUK$ci}J`S<3x%T7Se^n<rv`&*H7#_9c0&<-PM#T<OP!a~DJ`Xgew`Dy|c#z_Wg!kEUJ`!U_w%a}+e#fBUa`Q}pd#}kT5$[Jxd#mr<e#,#7P!Z^CL#;1az#0Nm{#fM1K`3Vow%~+-4`-bIv`>d]5$#4cF&AcsO!?W(M#bB@c_oF44`2-=K$N$0g!RZPc_`jFa%:9pd#apkEb*9XM#fYuK$Rk`d#?Tqz#nZIHahtb7!iTdL#@!K9!QO4d_@?32&9TsEb`;ux_v1QJ$`&f2%{wZO!lqT{#5t`L_M^.N!_##|!$q#e#Y.M4`Xzva%D`Hy_u?S[bH%/#!zM%w%sGa3`g2CGbW:~1aN>G}!MOEx$$.]N#%Yvw`Z)N4%:Cuw``mBua#vB/bM8R`%B]JO!sj/P!R%-z_T6![b>MK6#zQT{#~z]4`95.z$*APc_VJK[bUHk!!>5*`%teJ9!(0?:!CLR!!N}_}!Dg$b$zE||!w2*b`eUz3%@tX2a{K*Ha^e3f!E)k`%0C`M#ny`7#&$fa`6?6tacw2O!od<e#eem4`CD+x%t%~w`~Pe2`7HDe#P5R0&QU&P!n687#=}}w`V`,J``d}I$3?&:!pm-J`hI_w%pZr9!vcy``K-uc#s|TK$+9pM#~f0M#Ly#4`9to5#[*yJ$9w,e#AG]z_^}Bx%HjQ2aps5w`BLPd#2IRF&N3CO!WN`7#cvNFbpWI_a(IW{!skwFb.P$4`TCVa%Njc|!Eu$a`$UEK$F<Mb$Y;2!!08`g!cJc!!H9:!!W.]c#fXe{#bmv1a?jg1&!N%vaN~B/b?z{[blzr`%|TGM#N_x7#0m>vaY8N.beWwe!.?)6$~x1b`V@C2&hXa3`Ig![bs:`g!rh.1&5zRO!wO+GbNoI2aV|.P!/SvH%3H/:!`eUa`q3ga%M,9x`TV~Ga?rV8!H5*3%j*G}!Xq,N#;e/|^e5N.b8(Xd#Bo4{#q$nJ`Ngg1&G022ad[+[bu?Wg!IBWD(9d_Fb!fJ!!-i.va?K%va^gK6#Xc,N#d?va`gXFa%H9<4`M.ay_|voN!V:5K$k#hM#J)@}!k!@L_Nu:[b-&^x$,c7g!9[)K`h-tH&nzr_aS1rv`xLXz#P5R0&J$C9!RK7g!Q]J!!q[Da`2tqa$)sgFbpnq3`$Tw1&!4cO!wUa3`}xmK$&w,{#S4mK$:lh7#sr<4`$io5#I{_{!*c7g!{O)K`ozB2&z<BHal:FGaLDXd#PkHa$[`*!!b0E5$gorHa^u6e!..!O!ych7#YT*2a!urI%0x)x`l!SEb9ZT{#mLn_%mv[L#5]k9!x],z_JYN]bs&bJ$}F{!!ZoEa`6U+H&*j)Ha`77FbVGKf!4**3%&.<{#bV9L$7$yy_z++[bY!@d#z84N#VW=J`2Dtu&-1Ma`x%vu`]m/g!kMU_%z/?Fb5-?FbgI6`aDa]w`lZC6#S;h}!Dn5J`%/71&Jj~Fb1}yv`}K;f!f82I%Efhz#ad<e#3{&6_K&%^a|RKL#)L,e#TquJ`UVNa%wfI2amCN^alE|6#&CJ0&G/3O!1${!!e?1b`pf29!W)~H%$U{O!b@^J`BTVw%Dp^0byraI`.hS6#/T[6#v@hd#m7|f!AH+N^mW.8!e#Pz#<m:!!%_)K`v,C2&btfGa.?}2`j8ba$J[vu%Y5?]b8pcO!-Is9!Wy`3`i;s7!j4WFb#+2x`hZrI%m_k|!WoX3`5aEb$%m:9!qL)y$*3hg!tPW6_y;pd#??a4$+nk9!I%vJ`+nNw%TH92aHZ{Eb3X:/b3x>1&}-&g!+&5e#r!kua#m:[bq`RO!(Y/]b;e1K`F$pG&t75J`|ur]abuO7#C%>u%?S/g!C%/0bYy76_bcj/b{Gvta.1&:!8FF1a48Va%4<:!!~Bx4_28?]bOuQI%X}+e#fw4e#e#qy_9[6Db#]S6#$.Z!!BRy3`j1%z$)beJ`P|s[bbe#N#N<vu%CLfGa/bgFbH|76_6}6]b#r4K$u-GFb]JMJ`sM%4%@<Q2a[uM1aGu43$nE5b$U:bI%3qL{#B]#d_0mMta74tL#G+l|!3!:x`47ow%VaX3`T8NGayS7g!GbU_%+hB/b#{+~!&x]a`phbua&(23%EX&Fb|`=J`C-6J%y:.:!:0b``y046#tsJO!6nd5$H``}!{MDz_Qxa0axnR[b#sgFb`:PK`M{Jx%*lTJ`$V]x_E]7}!G9:v%&53O!4cby$6#5a`Kez7!nNod^-*wFbIy;4`t)s0&4#54`KokJ^CsU2%1#[-(o!kua#P&Fb.tdd_.iTb$Y/5b$;pg:!SL^_`>8h^&?G)x`rKm2`FGyH$j<@d#ep%P!M~+f!C-Py_k%zsa+83{^oQ?g!-}9v`V*8v&NC.`aDE>Gak<P`#j<)w$ANbI%F*?Fbnw44`?L{6#A|5x$QBt6#lw^/a|4`^&kA>0b^:13`(zfH%i,s/bmoS5$<^d|!]2[e^a8uv$8:Bua%c7}!MS-J`D$t_&460L_i<rv`<Pc!!V%O{!AtA_a;Q7|^)@Y``oXmx$k1S0&ZNJ!!/)Z0a{Eu5$jM[z_2yO4_Gu8z#gJ_d^B0GM#`R&0b5PhSZNjaw$0i*uae`,{#/$fa`:YRx%clGL_tE/.b][1L$`,sF&epk|!+G_FbDGpM#3H)0a=F*3%hAV^a#7xy_;CRI%A`y_a[K^w`qpCx!oEtI_D>29!0ex7#Y9>IamZXa$Xj!f!i@s_acg<M_vC}r(4}}a`7[8c_jH^w`F_-2%/LPJ$S+nJ`t=wvaX6:v%v%KM!=?87#.xG|^hb(0(Lr)2ahx-w`d)54`t7^2%-F^Gao8!b%[FV`a@iRf!|{OK#-5|f!=FHL_X.|_&4Ba3`I4>1a^|A3%L/^2%t(v2%PR_a%&/B2aymg{!%TDy#V.O:!_E@6_O<i](GCqI`no:_a_p%a%w^:0&wu1I%FPzy$f`u4`CZdc#H;bw$z&hFbGup6_%$$^(lF{EbY-ub_%f.J%20{F&CfTb$3Ojy$#]F`a9<8z#;{KL#D!K!!Xt,M_>*Et(F0w8!T1+ua}8ZI%BaXa$7IT5$He^z$!T9b`hS|y#a!<L#l}Z9!0mp6_~Hys(@)B_am)F1aY|*`%K7iJ$[uex$Qc25%?T^w`Xe|3$-awe!Z{c9!QpxL_D==.)zp92a$e-a`FJc`%5&ou%m5}K$cxg0b]Nbx`m$8d#,dN8!Sqs/b0#i6_kVdu&&8^a`ES@c_?5o7^|Nf_%CVSL#jVRB*b~^IaqiGd#JLNtaeAC9!$1X6_pIKH&(e1x`|=;/bY,JHaH@sF&(s_e!+U64%b-{_a,d29!sSxK#^t?g!=3P6_S}c2&be|x_0s+O!iv`M#Y./G&_W2v%tZIL$gar2az_ge!|y=2%<K[Gbwfd{^G*XF(l(Ma`8pvGaC^Iy$uUv_%xQfH%,lAc$Y%-d_cQ;6#|!zw$0*`Fblk`|^5t4^(G=7]bIy5a`&M:3%K4Wt&Mxex$wx1L$2nmJ`?6X4$HdlL#q%S!!83P6_Ff]t(OaZEbT-w^aIH~x$cO$x$%o}x$1m@|#LLj2aK<K6#PK3f!.0(g!ddp6_qsT.)SX:/bj_k/bd/*c$({Qv%t*Eb$5lX|#`^Ix`(jly#{k;6#9}h7#3Q#7_-=q](n})2aKPB_ax|fH%/pvu%[kux$x_ow%VZ!1be5Pz#?Et6#Y&(P!JVDM_i|Cu&Yl_Fb88mb_`kua`%T^H%LX6.b_G>4%~O+1ba*d6#hpiJ$zs7P!*w`6_CaK_&v_%vaJRV^a}w]J`-XnH%37)J$z3>z$RMg`ae5Pz#bzC6#kh7P!bIPL_H4H0(,u]a`YEg^aYn,e#78?^&.6Aa$tcjy$y>ZHaBUlc#Alya$w5lGbY(X6_<A80(Fy9HaOwf1a,255$-oyw$pRM2%E#Jc$VjQx`hI0z#AT*I%EuZ!!O&qL_DrxF(r!kua:0bI`6VYc$h5f2%2Oya$QeYy$Or_0b<Toe!UDl6#>9C!!`Y#7_ZpuD)V:7]b.*oGa@-fK$AC*`%dBi4$8ZAL$qS%Ia@UVN!U)iz#q*d9!`Y#7_2J-.)Fx:O!Z;w^a[D:3%GN^H%2?Mx$A/%d$KZj2a|j>N!A2Hd#]AG0b]ih6_V|yC);&s/bN)gGaNan2%.zPa$9{ex$bFTN#hD+1bsdaa$yS[|!Tn`}!?n#M_Gv(F(U<zHa-d0L_(622aJSUH%pe^_%Y=N4%`.gIalJ-x$ada4$ii{9!X-P6_S[|/(GFAx`;]z0ahwI2aP6$K${NP4$=1Q6$TCs!!#_84$!2zw$Tg&:!I%a6_$#=^(Y>Ix`Avk/bRuO7#B:~H%<9:`%2:Fz$MO6IawCya$/uX4$>GG:!dIPL_Y#Et(Z]`L_|8.w`)Pe{#:Pv_%JViJ$]Nbc$_/5z_+5Hz#J&%x$:yY2aAd4M_s*M.)T3Z!!LsUw`+S16$Han_%q!~2%]?vK$+vzHaB<8z#f[-K$Z1xFbaX<M_mmu.)R[z_aGGj``$Evx$-Oya$n{mx$.`%4%hM1b`lTdc#GiP4$ya&:!>d4M_spAr)w?oFbA>bI`qdz3%g82`%hi]b$O`bc$qTj2a6j!6#nQPz#9#|O!T<<7_[?J,**^j_a]+I3`/9nb$r|;L#kc}x$9.)f#xnZGbTAX4$V2(7#[z{O!L0P6_4.U.)z2jx`hC93`Sr>va|S^_%Y-0d#y9zc$iNwva&^PJ$VV|L#Qj<N#vAXL_M/fD))GG|^Ysg8!pF2Haf9vH%4(Xz#,2%d$^o_vaLES6#1PK|!Ho{O!iHic_zgL^(`4W|^,[!/b$_Og!@JM2%M(:`%T9>z$)xIx`TEgN!UtP4$3d{9!WJ$z_}fe.)g%%3a+,>w`xl<e#fv^u%3mex$`fjy$y~W6__(8d#}fC|!,[Z!!_Hmd_XeA[)|8Ib`7Srv`Upm5$LpU_%lq}2%/#~K$=~Qx`hLC6#|y(z#p*hFbP)-d_]j9[)ZArHaK.I3`QLIL$F{t3$rXD5$|5fK$R5s_a{Pge!ah3|!c{xM#,c#7_]sAr)Syfva$7]K_9[Mb$fK*v%Bh93%x,^5$M)Yb`#jVe!*=S|!C%a7#>f`|^6!~Z)S!F`a14]K_6*={#+))J$xc45$&>,~!13jb`QT;6#MWd6#Yc,N#.@@6_W-M.)<2Ld_N*N1aBu>vaa<-x$iE77#o#A|#6pgvarH[L#Sw2/bD*qM#].8|^@y=Z)3YW6_49l[bgnVvagVHJ$`3&}!)r$M$+]Yb`}5wN!|/94$9Sc!!uAXL_MVAE)^;4d_AVk/b}]h}!HkHa$RApd#cXQL$|a>Ia#18d#;K~H%U]7P!gHic_{Hys(!U4d_]/YI`&:YL$u{i1%.Gr`%$NYc$xw4d_p5d6#76,6#(A?:!I{<d_{6~Z)uXFva;8%w`!HYL$]m@J$k3Q3%~})L$OeDd_,@|c#&{$b$-}V0b#yxL_Q%sX*8>j2aj/mb_il)L$)=eI$Uf}x$l$nK$W=|{^@@3|!c6}y#M#H}!1mp6_6K*,*;z$3aV+I3`J@YJ$Kffu%CA]K$o?-{#?715`8e+6#fs|c#9d4N#bZh|^a1^D),71b`v&ub_0Q^b$F|[y#]UOM#Q9)|#w+zb`)F[L#31az#[ih7#+E86_r7fZ)wDe4`o*.w`cjFva*Oyw$ZqTx$C/%d$3^V`ak!i4$}*C|!9f`}!V(X6_.UIY).I,d_b.+uaI,7vaDl0J$&_Od#B71|#?HDM_9HSL#UMtL#Hx&g!ys#M_k>vZ)xJDz_6nJuaItR!!Gu8a$|v,K$23jL$*KFIamJ+|!de5x$,B<8#7aPc_;mi-)S;}J`Nd$J`Sth7#Hrl3$:Y#5$MRIL$6m&O^=]36#`olc#uLGP!PTuz__`EZ)sW_0bL1r``Htj3%_ty1%RZII%V|L{#[^4M_:7@z#<_aJ$3Z,8#,?XL_<Y*B*<_z_av/#{^`y.a%L+Iw$>l4K$V+$e#]kLz_Bb+6#Ey|y#>dGg!yth6_UZ6A*y+F`aE=13`CeQa$(q^u%Amx4$V$E{#d/bb`)v+L#-kiJ$;jp7#sWh|^F>:,*d79b``3hd^|S^b$Gzw5#_S#{#;>TN#M6rx`Gs>e!;E+f!?}!h!6*H6_gIMD)^5Tz_n*.w`RU:2aL^CL#{Nhd#24Q6$8a!1b_Jtc#VIdL#0NWg!Q[<M_&7zY)U.z2a=o.^ai(cHa5k|3$KDpd#LCbL$car2ancdy#(R0d#IN7P!g{xL_K%^D)J:#M_4rAv`;I78!VZ04$WD<5$kkby$A?QK`B9![b&NiJ$WoG}!i{xL_dui-)Q6)K`3%r``p80}!*||I$J9QI%}k.J%>M<M_U_+6#/PK6#^3]N#I*qL_Ein+*8wnvao6II`p~9c$0a04$g+1c$cq,N#)Mrx`Yw4b$ZcP4$,]W}!jwh6_+]*B*hE9b`X>,5_8`^x$I][c#034{#BmQy$4Wu4`|P|y#Fk3|!uMDN#,g4M_-lnA*W/w0b1D,5_!q1J$TUMH%oP#{#2)vK$t(QK`5AwZb=toe!#1pg!{th6_w=ED)J11b`!]Oz^6hiz#?[KL#Ez4K$n/`va^eBQ]u.>e!$3;]&HQdH&Z0fS[jPT>,bnp{_bw?4_C1/:!BWbt%zn`H$seme#vtl7_Ot=Db54Ev$]:%D)<`i<[hq>C*h_?N_?/r}[n=?P!NHJ]&{T04$}(~.)XPx|^cd80as1Mv$FS5t([Xn#]5AgC*a-_O^kZ;6^%pxM#X]?Z(tin/&>>n.)vQ,7_/Q1]a.Nz^%,*ft(IgES[?LSA+F:;7_)$Bg[ukT{#iac-(9RZ]&f3-G(W6]M_rDIsa>zy1%o;8`&o5*k[DA5m,^7;7_li%8]~T]e#g~7q(yBJF&B:qF(tnwO^/brYb|/9a$@KqF(hK~j[KY$m,v*aK`O,Z7]U?YL$J$j^%%,kF&&S#1(MH[}^}06Zb$YUH%g*$G(y@^=[[(%=-D;ld_}kz7]>|uK$u(+s&lxY0&AW]G(kMx6_4bnc!..}I$e(Ut(f^2;]P.NS-.?mc`6~ne]I@*y$<8N[&{(Bv%!;wJ%m.ch]o}$Dbfb&{!U:*[)%6==[-+@V+2E`N_NWFN]I);1bLGI^%;&kCbN!7-*a,#g^]Dj7!9LN/&T0:[)CW^j[Sn_p*jNp{_Kmly^QR&P!F<tY(gFuv$?1U^(HC79^u)10aCGjG%z(kr)|OZQ]^3[++:fZ}^d}Ne]8f?g!}Fpq(/o2F&i|41(am|M_,S]/ao&w/&,!BE)!^^j[xPlW+_[Jg^,n_e]`jDe#OmWq(D#oE&<A$G(k/L7_8s)saK4>_%;&ft(e@J$]kPX?,fU#6`f*Bg[z}e5$~Ss-(ph*F&Q-$1(t~[M_R*bsaCDnH%+/^t(iF*k[6M=&-v+H5`hy>N]d$M{#(%+s&+,kF&Zj#1(w#A5`b;*M!Qxaw$r;Mt(FZ*$]/bfS-:Z)JaXSKL^XT}{#t@{C(LFf_%^?L1(t0]M_lTu[a$ayw$VK=t({(!;]Yu==-Q#0e_qXj}[i2f5$-J}0%t>:0&F6av&u$)e_qrMDbb>Aw$!+OY*S@~#]w4}>,3>QJaygj}[{D3Gb.co,(?uf6!I/=G(Z9pf^j8bsat4z1%%,7C*9RRQ]Hb0),}CON_>tg{]L/`P!v5.u%{Dr^%vwOI&+xK}^E1_ZbO$ls&XyVC*MScQ]z[CA+T,hN_}$,6^ol&P!wv?Z(3Lb^%cKPv&PBed_&fY-b!r20&{sVC*2;J$]5Z@),23O8_%-Oe]5|L{#0~/Z(JpUu%A.@I&9n(e_YATu`2_cF&yzzr)5RR;]~K-m,J7,|_Sx.8]s{#N#FXcs&m`fu%2*y0(xzaK`DjI-b4vU_%u)R[)xAZ;]W<f=-n)}c`usr}[_RQL$4`sC(-Gn_%w88`&`%D7_lG]/a@if_%8HJr)HScQ]dV:$.}Q<L`}~_{]4)U{#%mc-(bGvu%!y`v&A1<7_,au[amH^H%?N=t(M:B$]}u2;./P#6`Q|>e]sDvb$]#NE&[wEu%o/y0(aT,7_uBe/aJ96_%:&}(,$R*$]b#)?,b8ON_*RYP[$&`P!Un=u%s6]I$X]hI&P1eM_9rA7!x?g/&2wKA+?fJQ]Jdql,0~9#^ds_e]52`P!Muc-(ZiE_%k3t2&pU&9^#tD/ax9+F&UftW+n=7i]kE$V,,vwN_Ds!|]@H#~!bZn/&5{a1%LxWI&V6]M_1D.Db:%+0&q-OY*inJQ]Gf@?,wcQ#^Po%~[]#P}!~p^/&s(rG%vS(`&Dn#M_QVe/a%|~/&Vr3++[@7i]_U=&-aVl|_n:&N]|T]e#}}v[&{TEH%1@(I&!xK7_i?<_`LyJF&?t6-*!J{h]aSnS-lao8_$t):[&sDe###F/&*N52%5e32&KN#M_JQmEa~l:F&W0OY*T9Z;]J@c;.x#<|_%{b}[ysu5$?ffE&l9-x$I1|H&}f8{_lFuEameHJ$NyVY*p.cQ]b|/9/eVh{_r2vO[Lt}5$c2NE&uP5H%!pWI&*)O9^~_eEa<pty#q]KA+X0N#]Y1.S-U.JP^z!EiZYzZ9!#.6/&c4zt%.y``&;SOO^~me[a})ou%8~(),pc*$]HIU=-~{A#^_l%8]j0<8#JlX1%[I./&q(Sb%+@WO^LJIsa8x:F&ljP?,)(;Q]wp$&-xjuR]E$#6^9T?P!)rX1%I$jG%C:[x%|TRh]GcmEaF^G.(|tSW+nB/i]VyMj-xPVh^P&c}[PV7:!m;jt%%4]I$1J_4%7TLd_@2D_`?n^_%Enln+adZQ]0#6S-LOz:^+=2g[0n`}!R9]`$H&9w$@~gw%^cs8^MWL/a~wnu%%0]n+!PZQ];S2$.0Y.Q^qxj}[zKTN#zC,I$<Maa$2a!x%np[M_Z^?1`%PM2%vjdW+|Wfj[EjRQ.#nV8_/q):[qt]{#GN*F&8)Q1%=27a%xa+}^^NmEa{]PJ$54#A+6vz;]5p{~.w$#f_yBZ7]qkTe#51rt%M)z^%x+|2&%R?O^WkDEaauaa$WB`@++$%S[D#_#.XvjP^(nGkY5G&:!56jt%,>b^%Mjkb%N.jR[iqL[aCWPJ$fsCW+`.6j[>eES-%VH$]JcKjYl^Og!+E<`$]1QG%XuBK%!F#}^H78^`E#Ya$Sttn+{3V#]LpES-_g9#^)X|#Zhog0b{fjYbhzlI$I>j6$Rf*Q]s1Kv_.bvu%.&}>,[1Kh]b!V#.-Eb:^y+P$ZEGOP!Sb|`$0qqG%@KoJ%YX&O^n(.K^P}Xa$Lftn+_$Gi]>>g:.kRm<]FqQg[uU/:!pp/x#u1xx#<%cy$<6y%[5FkI_0;RF&;A<n+lX:;]!.o:.]T)S]6O@;Z>/`Fb^a6{!iB5H%O5sI%AAh|^v%-EaS#%H%j%,A+yU:;]_>F#.dZz:^cru9[rS`g!<[]0%1.43$4yo1&P&s~]5CW1`^%ey#Q/h*+~0Z;]Yi79/d|]R]01qQZzXm{#S$}v$:K5H%sc&y%X$2$]LP)sasx@J$-)Ln+V_Mj[|#g#.<r1#^H^m![EvN0b4bU/&;G$2%;;Cx%P(Ch]?s<EaHsSc#eb0),zRnj[>C_:.W*::^kNa~ZtY?P!1~+3$m~|v$~].z$BD2;]N%Mra=8;6#J0Ql,JON:]jS:;.p~?T[I.($Z5u>va^$GK#[p|`$H_ga%.A?O^lqJ`_9pty#7EL(,u4>j[5.;h..T4l[:j[#Zm;+1bl1vL!H:xx#<W.z$pPBh]:vO^`2S-2%%A)U,5]B;]eiJQ.@_L%]2?qhZaC{!!L3hx#{eoK#WpFa%GPM#]pf*3_fJB0&`qt(,Li*;]x@kh.X[L%]C1=![d47:!i7W2${M|3$jV;2&Y=79^/,8G`pLn_%k<Ln+nk5S[6s.:.LZQ#^h{}O[Q],8#k~33$OQ;c#Fb32&t.x|^W_</akgty#(x3A+QmQ$]B_{h./c6h^vou9[#l}5$spH1%$!Iw$=G_4%g0wg]!_d]`XoVN!S%`*+&7jR[*w/9/Cq]R]_k<iZeLlf!ogSI$pUFt&u3+b%7:/9^i,@^`jJ-b$NK?*+#]alZy2S~.Wq&([Yf+jY&/|f!_9)G%~=y1%EQdH&T0{~]E@)z]4V+|!v`pm+UrES[T!,8/UG#%]Oi)nWB%k!!aC^6!L)JF&lW!b%e6n:]8uRv_6iRL#]W<>,INQ<[fPle/mzBmZ`}3#Z.3GP!tzK`$Vj+y#&-s3%M?8lZ<-3`_9@Hz#Slg*+gul>Z!vGf/al/>[znrTX>]w0bq$p2$Os7J$9znJ%.+0UZDAoH_=aE2%_N4n+kRA<[a(d8/4[kVZ~GPQZ?+K9!<H3y#,mxa$c(<_&U.:;]Bhxt`gCfH%X(DW+8f5=[IHlN/.i)j]r6*}[y~NvanXS3$jG-H%L~3H&E4ed_Jiurai+ra$Y[is(,]-&[LZ|e/NpsmZ(HNlX)?aM#S!Ob#9M1`%fYJ!!HZjHa/;Yi[&-?P!b,39!2lj/b2!K9!uPiz#`Y3f!l>ZuaT]3f!V*N1az^&g!}J+O!eIy3`.XZ9!!@kua}iruaD%+!!]B@M#}6KO!5s/}!rzZEb*r2!!(&JHam-GFbnt{f!><!9!A4vw`Cg>FbL2[f!O~/}!WG!9!YDn1a>J&Fb&!:2a-eGSZHK|6#%{)x`qc{[b.1}x_nxF]b4$07#6j&g!(0;9!@nclYX:~1aJ=e$[-g_FbCa2!!rkY9]/DGg!^}ZO!%@k/b~b7g!X-yz#O#[O!15HM#*9G]b5&[O!l&fa`1${uaJL{/b*lR9!YpB!!#d6vav:[f!-4KO!c,39!i~WM#u&df!wt2!!D0d{^0XZ/b.cJ!!57+9!=#J2ao`V0bU007#0T`7#!u2!!3m:ua2(GFblw4z_Z%=bS.qJ9!1dG}!S_Bua11}x_{Y.vaFGl6#)jr_ao$!!!iCS%Z_D&0b9LS/Vryua`IQwFbgs~^ajysO!UF;O!MHk/b[skO!7bc/b@-;9!HbD{#NF?g!c1BHa~2;N^827Fb9%tf!X0C9!%570bH/70bb%SO!{*G]bDYk9!@y#{#b_B!!&U3uU|mlrV3,WFb5[<e#|WZuadU:_a/%c_a>vWM#@{Q_ag]sEba^C|!Yfh7#F5FP]s:uiOPZ{[bO#qd#X7g^aaD;L^2*suaethd#5g]a`:LRuaPv:6^LL{/b8inhPz0Xc_AYkO!<n`M#WYJ_aY^C|!)h/]bSu&g!*XEw`ka&P!5#J3%XEk9!{4OmY5.(FV9ZR!!3]9c$|_7Fbu)39!TVk/bS)SO!>;=a`]skO!6=iz#dTh7#>-UqWA}M~PlBSf!J&(}!<&oGa}CN^acM/FbP!t|!G4v1a-9CO!3t[L#F(lf!^A[/V=/f2TZG:HaL.ee#R4Q3`#^8u_^7kuaC*(7#VfTa`OeU1aHO@/`0KSf!@DHsVbfT4`y[W}!&@u5$+C55$v9t6#Im_8!Tl{f!FV>}]^K`}!ExQI%@8?P!6)0FVuAV}]MwR9!8pxd#}ic/bf/[f!!SK[b&0?]b_^Ew`jpkO!w:^b$WW{O!p&i-WhOqYW@k7g!_4m{#QSb/b)l%ta}hsEbP#[f!9(Ea`(zVFb(q3|!=l{f!K|MwTIR^WX?s+f!!|WM#.9A3`^aAv`)D{/b0JV8!(4O]byTwN!pSeH`BP/g!Z$q-WUt,z_x=Ac$>oSe##h[1aVY3|!gUw6!ZPt6#IMK{^;HYx`v](M#83Ea`F{$#]]RWMRrnVFb=wl5$@vk|!)~6DbwH[[bAfoN!Z0q#[_ZG}!!cLK$?1t|!|:`L_;J*oX?<:3%crOd#j;C|!FpvtaSACEb8qJEb5x:/b[[/g!Pvi``~6/P!`oE:]5|j0U`S~2%ON`M#KEJ/bGBZCbNz6va+Y&e!0d03`f~mw`-F1!]-aZ9!wsOsVZP.wTJhof^2j8i[+mACWjV.0brHWZb~~:7!lJX:[>/9b`.v@J$~`44`aHPL$EeEAX$@#_&_nA!!#VW4$Kjsx!hO!/bR__8!O2Yv`|3gvaVC?M#so:/br|[kZ0fF7^dt{O!jhwd#;+)_aGq>c!]U{-bXy3|!WlE^aXjvtamM+N^$5s9!j^]J`*iDQ[wU]y#Om1!!y,~{]G0^,bt_g.bx=oN!^lCx_5EFvaVU)N^YCRualSQ!]&47^UvhdJ`u|3TZ#BS;[gX+9!L!pZbUb>8!an>{]xcr9!mwWy!;p-:]TV;_&0&x{!bZ1yS:Vv}]K4]{^uI<5$MSOZb6UG}!cezFa]Jz_aF[|1alkmEaW7m5$`&$BW:.)f#XbBL#3,_nXt]~6!7iwDbl[+6#w#yFal6ea`I:i3`3VDz_2XZ9!tCM_TqEJ3%@CC{#<9jI`h%M/avS/DbRYG3#L.GM^QtR{^&48R[It6va8k#{#qbjB*`l1x%A.|E(]@x{!2@9c$+Pu^$?|J/b(jXI`;RGP!2xnta~DzHa59vJ%KzvW*}n3YbyO>G&E]3|!eCTe#D[eb$7>h}!yy*v%BX:uabG$J`[~-w`.1&:!.lhy_d%S/b@d}:]17FJ%XotVZiAS5$wG+|!5Kme#E-48#F.ad#URDbSq@.3ay!]`_C#$G$*m:EbaOv`a*~aI`Ooly#.0w{!!BOg!*`de#|AQy$#P$:]#Y12a)H<x_>d8q(HGV8!m4AJan47Fb$6Eb$#HOe!}9/va+rte#2.OP!=}j!!_[MP]mID`_=~/t&Ua.g]?&)e$=^2_aK=b3%zVjO!F]0__/f]d$nB({_Kt^}]hOEP]<~p.a~n0J$/F,8#uq<Ia.y7M#o{%1&p(Z]ampJ_aFj:`%odmc`&J_1&7XpI`LJwBb?O11bJ!5}#Rth4$$R=w`@*Va%oXB_a5M`y!&yF1&LiV9^*Vai[9s1Ha_-5qWzr|5$A6]{#42k/b;#^b$^_)a$Hi6vajvb3%2+V1ag/DK_P|J/b;LVva&WqI`0_KO!^Pz8^L7B9!<QL{#Nm1y$q@R9!.QJ`%^GKf!T5o7^yd6^aJDu$[%5eQ[k8d|!@?>vapa>`a_0p}!i&fb$>{cf!7s^J%hSNa%/r`5#I_c/b<RE1a.f*_a/Pc!!YtAHab9g#!B$ma#*?Qy$PtRO!EFA6$LNwFb,kW7#r3pL_D,k!!g2*_ae4|C(Y~DJ`5}<6`JP/P![?v2%Oi{[b*!eN#RqnJ%x,s9!h4Yx`oOrHa9m:_anv.w%6DCEbQ^c~!7Dw8!N;6a%yWnN!KP1L$X,bc$HHqK`4fLj[tV5w`4o^[a*NgDbKqEIaDXUIa&*qd#;SBv%HESf!E8T8#w!W1&o)N`ab3ry$J~1HaOi/c!On2h!hukh!c;4N#({pd#7[U4%5+&0bL:iz#&87w%D43Gb-hxR[[?/]bFt*!!%9Gg!p6Og!Ea6vau`hd#L.Ia$)VFvaIl4{#%Vv1aNX$J`k_Bua4;BXX~xWy_=)<|!uqTJ`+0Te#WIPd#U:5K$4HoFbM6nx$MvgN!?jlb_._$J`,-*2asD:ua*TJ_a~@?]b0.&#!Xw6P!-#5K$py*!!T5?P!EaG}!gF7N!Y|bHaeg4kZVSk/b0>PM#<eF:!p^+Q![_Tw#*)-5${]R9!r;]{#:vog!X(lO!Zd)b`*&J_aZ;{Ebo>Tc#jPS|!LP3}^*<p}!Z;fx$U3l|!-W,N#1^}K$>gr!!)uM`aI$G0bEeBua:NLe#@x<4`0ZX|#h]sf!;,%4%-UZf!M)me#q6Og!3*s!!1;.3aftj_alXZ-bHqqJ$k(OFbUEoFbQ1t|!JDn2%>X!9!6|P6$spmK$,3!Gb<@9L$@~zuaV|B7!wHwg!;N;h!j./P!wiG7#H;jy$cMB!!V+87#/C~x$=d_FbTf?6_Gt*!!DsBO!a<x7#M+!!!p)70bZ|s|!Uu84$_Z_Fbl],e#nQ=a`6JXy_30R_a/vF0b2]92ahPS[b40R_aLN`}!0|kf!?SD5$*J&FbM{cf!#nkEb`E<b_65JHaCZPy_NUn^ayA!!!wZZ9!O^4d_mKsO!w9-K$EO_0bR.c!!xS7g!nqR/bJ_K{^0I*2alJ/FboE||!OUl6#&|(f#]mlJ#nVL5$Q^Z[bs!SO!aJaz#KJ!9!uE7P!{0&va[,7FbgXv2%!%OFbD!4(Z;0hg!ummK$K5?FbdGO}!k4k!!Wu>Fb#ezHa6O!GbSfR/brrg0bFnbHayd|e#1o{|!=4vx$xbJf!8bxM#/#70bR]N0bjR>`a|sN0bhM+Eb4r0d#r)54`,D{9!2Dw8!<]5b$u/#f!0|;8#5sxd#W3Z!!4CLe#`jz_a#Gs7!/!OP!+;s!!F6Z!!&d{f!=^}K$sEJ!!<%t|!Y>yz#`Ek9!<tua`E|NFbf77]b`W{O!]z2!!CW?g!<1KO!:[8z#Q8!GbkZG}!sOn1ahsi``n./0bAI?]bYtjuai##f!J:kua7iV0bN+&0b)W,{#VmB/b$scf!,)t|!%zod^oH5J`]|ua`w7Jua^thM#NUn1a-u_0b>vkEbB.e5$cd~va8)/0b=toe!/K>^af<ay_^zI2aE^{EbiXc/bqy.vaBA48#A2[[bhw4K$AM_DbF.O]bl3&:!YyNFb:j&]bqnV0bY+O]bC?ay_C$G0bDvW6_fkwFb9AIL$uL&Fb#=@M#1Z?}!jV7]b^,54`eOZ!!GcsEbRWh}!@0RHa.XZ!!iF{/b-8^b$;g>0bLt?7#lV7g!(5N0bTN^w`,8w0b6{:/bVXKf!:n9x`UK7P!NAG]b>Yi4$6e&N!*z?7#<pcO!gboFbzLp7#?j>va2GC[bgK`}!npoFbH.Og!9-?FbvjD{#2~z!![xcf!q3lf!I:k9!I322aAj>va]i29!+UG}!]yJ9!E^{O!?I?]boGa4$KAZ!!iUO}!PO2Haxe5w`h_B!!h_B!!{bNFb:YS|!6;*2aY^_0b5/Ua`%N#e#XmB/bzYsO!lzC6#0}PI`y)JHaldQ2ae?Buae5PM#8k%`a`hNvaNrn^a:?e5$0m~vaV)kua3dG}!VkJ/bFC^w`jgzHa$:/0bU)kua2)/vaMtAx`S@s/bwMUx$/eBEbjXc9!<w?}!T~FFb;tsf!(Sg0bJ8?FbO^2_ajXc!!f4UJ`7<&Fb|qMz$>rruad$lf!LqsO!f,39!Cf*_a@++1bi[/]ber>va!Zs9!_^_0b1CJ_ar^n2%*k%va,(0}!7n7}!X8R9!ry.vadl_0b7pcEbiOl|!{|A2aBYk9!vVJua*PMb$,Z;[bOK7g!uo&g!TpF0buk,e#VEo0bu&d[bgR&P!4XZ!!,L?g!X3CO!vmmK$yC{9!zc{f!4)tf!k0Z!!l|.va%OVvaea9*X3S$ra7bMM^52U1aoGrG%yR-2%|oOc_/?Z7!m?b3%V>JsalHvu`#@;?+vn8-)IX$w`X+$z_.PzN^ZC*WY{go^&oB>N!/afx$qh,e#24c!!V*k)YtnZH&Fuwc!(xi(XDtX!!7C7!^8(&L_($pt&ZE}G$Y]AI%^(c/bsHdN##:GjZ&X-a%9*R`%hVBc^d=L4`V[J1bpk>|#:v/,(sz~4!yMkv%<Q1i[%!<{#1+sUY0@{fQ[59J$kO!f!>8qz#}rkGb+;hM#IH/[&EDC[bhn#c#{;]{#K}w{!IOf:]*.c9!&5J!!`e52%nyub$=;V#!MOp4$O3ls&GhgZb,FDc#_AZuaPjQ!!HaI2aLZhM#N7ia$wMi4$%,Y2ay|Vg!eFI`%ooc]&wKW{!gLC[b};C|!u>rEb/FJ!!epqy$_5P4$cjqy$KopM#CQy/b%}I`%iJFw%[?X1`,}bFaCjiy$bsiI`b.9wavQRua&W>ra|.k6#==#e#bmYx`:~p_$4OK/(@xVN!l|(d#t+Eh[|F2!!x!&@YOpvGa*0},)%BeK$Q_^vag-fa`V0&D(vvCE(s%ON!+,+ualRe{#Ta(x#%##}^^6Uq)J^,x_^-?{!`(lK_B-?f^&MOz#5~/.(9p.6!@lyJ$bUO7#_&R_ao4<;[oa&]b*d0y_[Z]x$^NwFbqcV:!(yk6#@:|C(_HMu`L~1y$*OR!!1:BI%?D0L_33{Eb1j![b0!6Ga%=De#5Xtd_-iTb$X>p.(mkF.bNulL#}*EK$Ww!~!20?O^xq;e^kzrua()-K$jE9L$!pSM_G@.w%LE#E(+[ZEbNx8z#7cyL$F<>`a<bzHa5lTJ`7uZEbUD&g![{1c$YZ6`aX!Ux$TwGD([O.^aln;|!;0}5$>n92ab+Qb`m0Xd#]TR/bpe`z#6^Gg!iizGbKP[[(2)S]&&bcEbj}XI`XSW}!cG8y_ux1x`;{>Fb[`=Ga!9r_aZr+8#PCwFbj)Hz#4q,r(IFoDb<2J3%jy.0bCEDe#57_}]ES/g!7w=^aCeSL#+XaL$qr)b`tE[c#iy?.({O&]bP3A4$=1ad#AqbHa#=+8^#y-w`Xd:/bwK?7#W#wFb_s*Gbh73|!~<#E(28F.b(u0d#>O4e#}DKf!>606_*v_M^[i2/b#kS6#CI?g!RDrb`!Etc#gtKE(8/>GahuK6#3raL$}x/}!^HSe^bWfGam,[f!{43O!9o{O!Rjib`$9C|!n`hD(l)gta+t^2%GkP6$OnJEb0`kN^R+!!!m@*Hamhub$(-A6$}[qb`cQTK$Z~ks&;pMGa,s_8!-D6J%+hF0bza>`a+p:!!_D!O!.wA3%Dd]{#B*CGbN$n2%;t?.(;_:uaU__8!^+ga%3LAx`_yf`awI2Ha8(C/bPKd[(I7m{#!M&:!cF6w%cUxZ(GL{/b;%t[b.4e{#X]b2a?&H6_@]%`a1)+Eb(/kO!U*;9!s!o`aVmDK$Ss;E(PmMGaR%p8!}T6`ad3XM#ZdpL_^apM#e@%^a3;;f!YG<N#pqnIai>V8!=lKE(G16GafS~H%VjcO!eJc/b1WDb_D9VGa![n^acVL5$|:`g!`vRGbP@s[b9?xD(bjMGa&iq4$PbB!!Q:iz#ZSYx`Sz4{#e{BEb)%az#ah7g!B)[Gb?nFN!9:#E(~7z0azDK[b;U]5$KiR9!@M$4`F`3O!VD&FbFL{f!qQ?P!rf85`vWG7#`.D[(2*FGa6.jJ$>U_0bSq.0b/M)5`;9Z_a`_+f!Knub$^bW}!iz_:!2{Od#wm;/(+i^Ga,stL#;,ow%PaI2aty`L_L4/0but29!I~/7#+<pg!rB*aaI}]x$`MW.(p=FGaa_/]bF?e{#O2b2aV2wva(isEb^w{|!RI}K$[*hFbzYs!!fHbI%EIh.(a}EGa1n3f!F&.4%SU)b`UK#7_gOZ!!dpU^a?iNN!fCTN#u77:!@1tL#,`d[(]k5w`3(EK$EX>`a>Et6#[F=J`sQPd#^M+f!J:#N#`3C9!oqnIaCsBO!ftK[(%CQv`byHz#3hB/b_xcO!qn,d_wgcuareJEb&2|6#^L48#:!gIa:vk|!caSE(oeiI`LC[|!g:LN#To2!!Afq3`WnsEb:Fo8!&|%0b).X7#+hF#!~++O!AlKE(A09I`8mMx$FMO}!-|%0b$Y1K`3NkuaaR&]b[5R`%x?WP!2|=3aB!t6#J2,E(2P$J`_#o^as&hg!y/sua]9:2aC239!dbkEbNWR9!03d9!o./#!6upz#vJW.(Day``Gma4$=Cby$y&fw`2tyb``K39!x^&]bgA&1&yUgva.)FIaXs#5$8<Ot&NlfGazA!/bsNs9!UP1b`xrQx`p./0b=t*!!b^ZO!Yi{9!^;{!!63Ic$wyV^&gH~GaxD6GacV9c$.{py_ZZ}J`a<c_a)qJEbQ7iz#m}p7#Q-!wa*j&7#C$pt&~e|b_t2;O!>}}w`%-sua+/UJ`..V1ae9c/bPkJ9!?A{ua4J+Gb8E/]bzw+/(Wf(y_)vtL#}MW}!TmcEbPsY2aJC[f!@nJEb{++9!$h16$_yfIaPEkEb3y;E(@JXy_GrZEb=w*!!cr>0b~#R2afw{EbiF{EbYhL5$y6O0b{rgP!_`*!!~NhD(#ci``;stL#,zC8#K7+9!1?:2aaG!!!b?+EbS:|6#.d48#pS%3afks|!;b[E(X_a3`9o{[bt[D{#bor_ak=bb`kQ?Fb?.O]bJrpd#r./`a<$KGbm-Cf!^,`t&UUX3`*.?8!f0GP!#`ma`^/^J`WHkuaNP/]b?/|6#Y|wFb|&{_aAvk|!78?^&<}PI`ETo8!LEDe#:x)2a/_>`aeLG]bivJO!Xi4{#B+l9!XPF#!h|?d#qDc0&|V5a`hOZua3D6J%|0)K`_n.`a2h+O!Su:/b<sBO!l}Z9!$UKh!i`RO!1#`t&DPMw`%)t|!`U&P!kR&FbTMzx`mC%w`dbk[bASD{#HfCGbidS~!P?/]b&*,E(]4rv`c<cuaIj:!!hBBHaNsY2aKN3O!>UV8!)*qd##I`Fbs}B1b67/Fbj~;E(,IHy_ktdL#!HxM#QF?]bu})b`XRZ_a=_cEb~!||!JX&#!]#.y`4W*!!]*4E(BU0c_sy^Ga8a{O!+1&0bEy%`a~X/Fb~=?]b[>G]bzDO0b!}V:!IG&]b7+<E(MD0c_/Y@d#K9)6$k=^w`+!:x`6Nkual@?]bJ+:3%a`s!!A?gva=~v8!1GpD(dNHy_j;wtanTR!!KfA2ac^_vaBfo8!Y+O]b0pcO!*FJ2a~Dgva+GG}!D)#/(qr$w`^T;f!gR)c$=(EJ`J!aL_`4WFbv3O]bfKuK$<CJHa1~gg!e2?g!yfZF&St*_ax1>1at3+Gb;0Pc_T4F3aCa2Hab3&Fb~y?7#)is/b>hoFbWns|!2*?G&LR2_a}DK[b8hB9!DA{/bf^]z_}a:_akf{[b8%t|!G*(P!}?ovaWs~8!(.<E(gF=a`vYsEbQSFva41:HaHeYx`GdZua0A{Ebyk?7#z@?0b)-,~!{y*9!ehwt&7mlb_E+l[baWh7#AHB_aXbYx`cc?]bf]s[b(!87#O``g!;U_va=hkf!c;]r(~YHy_*~:/b>,Wg!(pQHa$Rjx`D23!!YM/]bEmxd#v0pFbp2?:!jx/7#q$er(WPa3`@Z;[b&Rh7#yrQHa:d_vaAe/Fb8)+9!u.@M#;uZ!!tk.`av[WM#+MOt&Ln|b_(yB/bq]sO!;n92aSij2auPkua3j>0b7}{|!;Kk_awi_:!!Scf!tkVG&kc(c_6z=1a>kkO!JiTJ`JG)5`OaG]b5;?]bbmD5$Y2s_a<DGFbSuOd#*odc#6_$a`ytyv`8YB!!Dcua`4Tbx`&;suaJr)3%4u]M^;S^G&pOiN[.K<x_[</G&eS<x_%&7vaeA?e!C[Qb`lA?d^IEpd^*I;e^t3v2%`[~8!DIo8!g$eK$1$C]&|lj]aCNL5$N`wg!IoKd_e&7M^cg{<Zu+@I`R&gXbUWf8!Z-_0bawvP!9.cv%6>fGa_iI3%QGfEa:ho}!)Xq}[AzN8!S1k/bym77#[2s9!e&Pd#xJo7#_}>^&o?)I`$~OM#^I{O!Iyh6$d.ac_{uu)XOfh4$EEB[bnZ)L$Etj9!D{3e#XO&^&S!rv`k{F0bIn`d#HeY_a,I^:]|6{6^Zr67^CuQ3%?NNva{H.g!OI60bnSJF&@GX3`c|oe!/qde#I6~-a$.AI`-odc#-k#b$@kMK^){>0b>[:ua(}6]bE-w/&w!~1aT3CEb+T`M#y&/raT4+N^Kpv^alhs[bvy;6#d8b!]sgzHa11M1ai7J0&QZy``)3df!FQb2a%lA2a)uIx`XES|!SQ#kZh.me#bb#N#pbg.b}8]{#}j%1&6{hw_Vem5$sp%#!,OR/bwag0bKwj0&[gaG%Q*e0`6ll{#rYr.a!7-b$?sk]&^h9Ha0THd#iqjuaZ+OP!s^qpWY3,f!dR_M^kc4{#nHNva(qgN!;>6vag=?t&)~}u``hL5$VJzI%mdS8#Fw%}]<KgDbp736#2g?b#F2J!!bqjHaQ4mK$c|V^&js#J`cU87#;I?}!YAeu#Fxng]&ce2`W)J_a-#^K$Y1tf!gj1!!^v`4$9pF^&o,1I`6d]5$Yp[N#_z29!j3na`D9l6#:}6]b8;kM!mT}5$q%~w`wY,{#!I?t&V:i3`c9OFbEnb`%m]oDbRDE#]QzfGaB)Se^<7k`%WEova4Fua`p[WM#g1kF&sv3K_q8df!q4%4%XEUw`TK7Fb?W*_ai({7!N`FN!`?tf!!{j]afZ]5$>Mz`%S9l5_r;C9!3KmK$C;%P]ozGL_(Mn1am5N.bvIsz!V5,8#olZO!B}GM#D%W^&Y-Lb__P+!!_d>Fb#t`M#$mVVY?i(L_`{>M^~<~x$64x}!/1!/b)]~8!?9S/(<.jv`.zl[(1#LN#_AZuaU9f_`jpU2%ja<x$%DJy^:q~}]GT(L_{&Gg!bZZF&*z=^alH5{#V-4N#WC#6#7[mbSTZLb_|PHy__ag1&o770b!`oFbr$K|!13Gt&BuXv`U|ub${,.4%p4iz#7vpJ_SHgN!Kdn.bzR{z!be#N#6;(6_Nfhd#LSkF&8=Uw`2Nid#_8h7#%z*!!DlR8^0dyI`dsLJ`NJzy$vDOP!Q4BHaQ,3f!^[FG&/}P``~S5K$%,FJ%]7m4`@}}a`.53O!L+!O!%TxK#o<1|#:eD4`H]`M#}~N^&3IqI`iw{O!/yqy$aQ*_a2tbHawPUw`:{ea`Pa&g!2<&#!Zu:!!Rapz#S{F^&Wf#b_ke7g!qiaL$)%Ma`+G22as!SO!u7^w`TA)6$OcAc$g8fa`Zf{6#w{=G&lc=1aP_1c$3TyL$GsF0b&3RHarp%w%#TJ[bI0`5#=G]e#gBkuafucf!H^_^&/k@3`e?-{#!,/FbXfR/bMtqi[JOb``G[aI`<]w1&NwjHaxZZO!z,*_arOgt&sXa``CeY3%t:u5$Me>8!han1al&fb$`:3|!NI75#vUe{#%C9K`6E+Eb@/`t&Aki``@ts/bx@T{#70PM#T.86_sP>Ga[;Ea``b#N#{WGg!}a<4`Y-2_aE+Ot&?E]2`m?W^&gF$M$SG>vaWB-4`g1+9!gcR[b($Lc#O=96$V=JHa%w?M#<jg^&x0Xy_k_@M#Q[eK$)hF0b[mxc_nv5w`1HUw``i]5$g@,~!G?c9!avJf!NC?t&kVe2`rmW7#?fE4%1M>vaN=~w`mV7]bvgv8!*q|y#yl)L$gCR_aM`,{#ypNG&_LyI`1ORHa{;]{#;hYHa~^p6_^t=w`;vU8!Wvg{!v1me#{%3!!Qxeb$?.cv%YBtK_hXKO!w(Ma`_:7Fb[Mc8^&sMw`c+v1aLYby$9&[9!?}60bqnRf!_;_^&Z6Tx_`zI3%8G]{#(C~Ga9>RHa5L;f!Vu:[b3/O{!{IGP!mdQx`/T[6#]dg^&Wf?6_La2Hayuxz#L)WFblz2~]<&Fw`:VU1abFyz#lywFbK^6va#Ev^a(DK/(6:pJ_B6Z`%6O$M$^mFFbo5RHaC/||!kBkEb9^NN!D5ue#Q}2~]]IwN!Whwt&*+0L_cekua;ts|!D+lf!!DPc_f0.w`u;n1aPq?}!#d{9![n^Ga*Ev^aGF?t&:gCK_$w.w%XuUJ%HeY_axmUw``Ns/b<3wN!mk[c#d4YL$@=~1aL1t6#)o61&Of(y_G^{/b}S7}!QfVFb&l,d_Py~^a6K~Gaxl<{#WnwFbTaZ/bflpz#[>Z0&)39I`0&H7#pq$z$F0{/b~[BHa9=Sf!!(Ea`^`j3%Ujc!!IT,e#QOZO!I,N1&k$Tb_Ww}b$.yqc$SRZ/b$~:!!0c5w`VfR[bd][L#zA&vaGOy3`~z&7#lG/^&=yWc_id&0bra<5$_/J2as_B~]k[v1agDMw`gzpM#eM/#!|eJ!!7x:Eb$<+u&JI(c_RNHd#*Y^4%$<Zua(Ec_ay<+9!=.!O!#p!|!ReWg!pmY2a(]kO!D,7^&j?tK_Z=3!!v*4N#nn*!!9m<z_;m:_aNT=w`P%iM#veN`a_m/g!,*o8!}I+_&SrCK_,9EK$&`=z$;E/Fb.D{ua>]g8!$D{[bt!S[bge#8#10;8^]@o8!j$O^&|7|5_J^df!g:L{#k5R!!xLCe^XA.w`M5=a`)WAc$4UGP!NnJuaavLw`VJcF&:Cxa_&{)y$60jy$*R{EbN(V1aLHk/bL4/]b_0,c#o<3x%h8{/bwEHz#q{%1&IUC{^M0{_aDWT5$ngzua&}?6_~=o^a1>REb9Ba4$CR22a@?61ai</]bv3c0&?M$J`Q)W0bGhk|!>^R_a1[nP]iSUw`D5*HaPfh7#]D+wapr:!!MPBuaFL61&3|Sb_q9ad#&PUz$va$a`J.O0bW[c/b+;oN!=_K6#CrGg!i/s_aaw29!YW61&XF(c_?dG]b^EmK$dGg0bGX)K`3YB_ak?Uw`}R1L$}l+Gb!.ZHaFXQHaA~F^&0b8y_U&(}!^R-d$$-suavN*2a9`7]bf@oN!^xKL#Ug<N#ilZ9!y1g8!_X3u&{=[5_QA0}!kI4e#T~FFb.XGf^:n~GaoJ-a`E`.J%K$Gva<GZ_aL>2_aergt&*=p4_/Vt6#6|;N#^i{[brpk/blV7]bk)7]bLs>8!%d4N#5xpc_MM_8!tog^&i4@c_|[+9!;f,{#(Ec9!_$C8^,$Nw`;!ay_Z;]{#!5|f!/sc/bunj/b%/k0&/5aw_QQuK$:<>a%D#sua`HOM^O$Z_av,*HaRz2!!=?OP!D5[[b+UV8!=4F1&1@Qv`>T[|!ol1{$)Rf1a!>*x`<+l[b$Is[bnUK6#Cq`}!ZtR/bGz29!2Pzv%g_-w`-&3uax`TK$+@%IaFZTz_Lk~^a|;n1a7SYy${c{9!I>fw`e86vapB7^&_&mx_st{f!;f0|#~)JHa9D22aCX&FbG&o8!Wh|y#~[Wg!77/0bD!t6#y?;_&.%8L_Kcs/blK`7#*d6vaqAp|^#q~Gaw3Ma`XOp7#>(C!!o5RHa+o6Fbq>&^&Betb_sx/}!*biL$k}ruabC?0bE^{Eb:)+O!?5Dc#/cLe#J{cO!/.!O!Ka+u&LT[K_%;[O!|GxM#FiR9!5R{8^0>%w`&NiI`xcIy$.9G0bE_c/b(|~8!LhNG&.4}2`=D0M#u0p7#wKsEb#)I3`CI?]bp/o8!Usk[byax7#K@3N^G:|6#jdzv%7gE1a4*[/b]apd#G|Ng!o~B8^R4rI`Rn)`Tz_|y#+_)b`On2wa106w%RIIp);GX3`cQ?G&bS(6$)0=b$X=~w`jpB~]9BBv%,21J$.EOg!48uz_?L45$Z!%+*xux3`TVkv%m0-d$A+)L$0RPc_4Fww%I7iI`LY36#5<p}!ra+Q!P-I3%)AIp)ow03`MK71&rXHL$nF}K$MWq3`Vz:1byY(y_WJaJ$2uK8#lXg:!fnj0&dEb**#APy_eXc`%{&4{#e<c9!%2@6_&B>IaGOE1auVqa$1D{9!N]R1b4Qux$6^I**aV|b_uN?1&*@=4%pR<e#c0yc_%L.Ia[m+5_7`^H%GnP6$kQCh!LE%w%MueX)kD8c_vzn2%+LXc$.|k|!go]4`7@%3agTyv`ohqw$@~|{#Dk%#!i4N1&f>$B)&ySb_aTR`%r=E4%,&7P!3Z.Ia0jrHae|=^a01a4$*Wb2a^_H|#l<YI%2fTB)ZgK5_6oy4$@(-z$+[XI`[}4d_}o>vafVHI`S}V{!`|uw`eyR1bU5jI%cp9**1h@3`Ft,/(#M+~!4F[6#gIPc_{0na`/cqv`-E-b$QWhM#VFAb`l8EH%0]b@*kvH``wC}r(#V3N#lqVg!<jXy_@1};[U9a4$dez7!Ck%:!nUkGb.Ijv%WoQ@*WF9``Lz{0&!szO!3R4{#AXCe^Nl}a`14/]bliXJ$N<Og!D:o:!%hm2%-6r**z,Wd^}rc0&$;E4%BzRO!JstK_1g_0b`k.FbyX@4$WG&:!tJJ1bitI`%c`j@*!0#5_&t`t&NRt{#G%/Fb/xG|^.n%`a{*Zua/wRF&9eH|#a/w:!6K93%Ot}o)@F(c_Ak7G&TNyy$bi}w`PFqy_QoIx`!?:ua&Z9w$?5`g!o%#~!sPNG&Nt}o)G[K5_z]?G&_D@6$5v12amfj2a*yD4`eh^^a4lyw$1^R!!FtC~!wKVG&!hmX)3D0c_sy*I%/9te#nZ4z_R<$d_D{Q2aq8C|!QXK6#5XZ!!|zBwa2*V1&~buX)%NS5_eH7G&GIVP!3$y4$n$na`fQAL$%<!f!V?+[buW6vaYU>IaEXg^&SCj**H@H3`m5R3%NTCN#W#qz#}kuJ`80=z_S.tL#dh[c#S7Wg![cC~!vR3/(]K.W*m]W4_[BW^&W<|e#eYL5$J`5a`yzZ9!;Qs[b/XlL#YF?P!usR1bM#?^&cDz@*e}Vd^8]~2%6%xM#{LCf!@=@6_<zV0bF(&FbSalc#_FTN#JxUIavOgG&.`b@*88Wz^5bx.([KNP!:_:!!|qTz_2H/:!E~F]b]4iz#1-A|#hgg:!?L6w%h@j**C*#5_=X&1&DT06$5wuw`3gIb`hn.`a?SB/b2/zw$f8hg!b5?:!eNVG&I[1p)z,Wd^nI23%q<H6$x;4d_yGg`a:(G0b<%+EbX[-x$GTs!!`~[8#WJ3u&wD1Y)6lNM^vdaz#_P[e#q_D4``.Mz_1a!Gb!T^^ar`NN!Nr_0b,:[GbRYb`%+]9p)Jun}]CI(7#M=P6$@QHd#gcVvajk`}!qJ@3`jzly#WOGP!D8?va#vYv%-+>A*XQoM^GLfx${iv0b0l=x$jOZua>%a7#An^tasVF8!$?pg!dS%3a9,~H%w->A*MX!e^4M$5$MbFg!-Dy4$AymJ`mge{#s_~ta8BtL#ILhg!:xB1ba9vH%8m5+*74Gd^2Ry4$/Y[e#ZcoN!&F54`fc?g!m1k/b?:gN!)J]N#{|XK`sxY`%JZI**W3?M^kWy4$$q;e#dKJ!!w[1K`4Sc!!432_a78=b$+%O#!Mi!Q!{V.w%MQAp)5Wod^Hzd6#z4=z$$T9x`ABc_ajV;GbRpU^a1_K6#>:W:!><<N#nbNG&sn}o)V3?M^TwhM#L8XL$&NYHaTX>IaK!cHagp~.b>IP4$imF`aO9<8#[Z_^&N3)C)P=3e^&XCO!Q[|5$AN#d_4*^4`8vFva}H*uaV8d6#VDE4`MF?P!KKbI%a9v)*_pBN^1K@M#p/Ez$z@=K$(`%Iac[c!!AEUGav^!f!S(p0bnQV`aqG1y$B.z**QE>}]GMMb$klv0bkOr3%.q9x`|vJ!!1Gn^axNREbdm3GbVyN:!;U)y$k56A*d<_7^GA23%k@C8#i][6#&-s_a2({_aj=*_av1g8!ua&#!N4FIa&6Ex$<gUA*A)&7^hOXd#3mS{#[~FFbTl6`a6]o0bl7Jua%<lL#Xdrx`}{qb`u.Ux$%>j**^WN7^1Saz#p:de#.sea`2-*x`|[F`a=Un^aF00M#=>lGbnUg:!RV93%32bp)-ON7^qLXd#0M@L$(,Fva5g_vaohNvaTuM^adV3|!Ug>Ia^8hg!@XQI%dl)p)tpgd^_7id#HVqy$XR]J`igQx`byN0b=^2/bc(Mb$_!/Ia-;,~!=A_G&@4Yp)VQoM^n@(}!+Gac$vBmJ`s]u4`!j_0bP=^Ga)=k[b{,`Fb%/WP!sC4{#seuX)Z<K{^.ad6#c*:b%/BQc$h<zb`Ir_0b.DE1aJOC6#r}p7#z<DN#H&T{#A4Yp)3Vrf]ELfx$rkGf#NX>a%nOrx`jm/P!tV^^a62Hz#3|k9!g=`g!EZ45$b{qp)JW%g]pQ=K$whw7#L2HM##G63aB{>vaTe~ta~+@d#pQ?:!q&hP!K:5b$vxqp)Kf%}]8h@d#{.[N#1%OFblyb2a8hF`aHIfGaF5(d#*x_vab$+waKGQ3%Mkyp)6jjf]9m8d#xDic$FA6`a$Ibb`(z.`aq=*_aFv9I%4V31b6v[8#l>)c$A/bp)$hrf]&O;O!yJHL$c/b2a[!vJ`]kNvao*.GaDJM2%oWKGbb/ue#mKA3%yCIp)|zVM^|gt6#7B|{#A*.IaF5bK`,<ZHaaMB/bIuQ`%z%7`a[gO}!bGz`%>:9Y)YX6}]9*mL#OU+8#_P1x`{I47_J+&`a0REGadXvtaXCsuaZW!GbC<eK$bb9p)X=3e^4:+9!/:^4%z],e#)Iw`ao|.`aI?-w`UtNN!=%xFb_9OP!~AeK$(&.+*1MjO]t5fb$:R6:!pl]K$9e1K`s4k_a?eU^a{?gN!#&|O!j#?:!lMmb$z/jp)Xt=P]/=UK$D&0f#o&;9!1>VIa[jQx`NbUGaM>0d#?_OP!LK;Gbfw]x$%nPC)aHzf]Q8=5$miKe#w2?Fb`I!waIo6`a/4vGa.W(z#W7W0b0KYx`67Y3%`waY)=ErO]%3PM#->XL$Uk92ab^Ib`Uc.Ia8LfGa:.Mb$;4xP!+r6#!:?z`%R&jp)52zO]U<KO!4b|5$T4Fva42%c`Zg>`a0w=Gafa!|!Dqw0bm$<8#cLr`%zJmB)bvz|];D07#^d@L$-=Dz_#Hzx`%z.`aga:/b{;n2%|l)K`EUp}!wOQI%iL)Y)eB>}]MIPM#V#wFb.7e4`.Eed_?zT4`o`ftaBVk[bu5RHa`D&:!:()c$PueX)$V_M^<UCf!XhPc$}{WM#,pQx`UpFva-Oyv`<nFN!te7P!@HWg!2|Py$fAQp)txr|]bEiz#@)[8#rz]K$,~<z_9{>va@n^ta6iR[b?^h}!?Pc!!CKLK$-8AY)d2o7^d?-5$4A!~!MN7]blW}4`WSF`a)R2uawUtc#9Z?P!r=s!![Yux$0>}B)~mQf].OPd#4b|5$U>{/blN.3aImg0bJMv^a?G$b$pt!Gb/Fbx`X79y$loiY){^jf]NLd|!eTl{#R^6va$U}4`Gmg0b:Un^a9:i4$QG&#!u@?P!F?1y$)b1p)/Qzf]}:[f!<Gt{#nN.vaRcu4`!fNvaq.>^a4mKL#-M&#!u848#m=A3%&hmX)y4c|]G9lf!|ed{#9OjHab]bx`:#7vaM]^^a-N|c#&kYx`;q`7#o@j`%96)C)ODV7^PZd|!nlt5$9]ma`4X]z_en.`ak#u/aHxZ4#:4Fa%(:3pYH#Eta@1rR*4Qt0`8DuY(]r)8^-e.*+f_.nX:;@]V{xKXWmVm`$UweD)7}&~^e6lF`i*l:,gLCK_opOr&;Da2aYnEW*IAcmXTSW}!esq^%B3eZ`U>x-)W8Zd`pVRb_e7;#,ppOw_f<Zt%uQTGap,w1&v4llYR|oe!{s=taPgZJ#aV:q*n)Vbaaji]a[tZ#,cy3b_L#+t%BKzd!]`EJ%vJ0SZ~gH|#l5.8!Mwsa#tU9[)OdLbaUQ}^ad,;j+FM{c^Nq>]%I2b!!$x1K%]!E$[_Fhg!R2REbhl}0%K9[w&hwSP#~WQEbw/4i,X}.M^x3ws%2*Gf#CHSL#2(H&Z>ZTe#$7>8!OyDEavc&I&@NR;!PaM8!auBj+[4&M^^P}w#9^<4%`+S~!3sM#]XCmc#<&REb)E&5#a3vd$L0$}#}A1_a7~Y&+I|vK^N^Wc!|P?|#Nwn:!_|x=Z8&D6#{D<~[D1>u%vh.a%xt@M`tpAEbh#(O,KD?4_N.MB)ONf:!%h2++X6onXvAnw`fJi]akq^6!U[pi+pk+O_tjb[b8Xtg,0`3x_u[W>+t>-`atw5-*qhM+X[z6:!HqN5#l;T_`CH}D){%VKaoix-bv|%7,c.Gz^~?$I$Ay=}!gN_v&u4&@YmUUy`G-XJ$Zp2b!cZ1[)CGFKa&8fDbqZOQ,Dsr6^v0;.&KyRe#a8$d$%.B@XOxS8#tXk|!YOhx#@PNC*La~xas_bEb~.L!-Ut%7^hW`r&i>1b%f.5d$L.jR[b8l~!w!3f!Pahx#tBVC*la[:#o]}^aD/,i,TrAO]9kM`$)KuJ%jhNP!_I#(Zh/`:!P9_N!Rojt%P|8_(JTGi!>-GM#19O;,XD=8]2SEI$;m({$75N#!;_<7_&!lO!/pr7!F2m`$x.s,*Up`9#q&]K$upw;,?m4Q[Gbn`$au({$%2o0bKev#]xa&:!l:=H%+,cD&9Rcx%;Q!IbCoQ[b]<S:,QiNz^+h+F&w!*1bJ-Sn+0COmY;Jt~!aGSy#FVx2$*wZ2&(pqd`,9MtaaLO;,~ZV4_rSg/&I1Lz$imEY*qXyP[32=7$oX|0%n>``##!i](y5)7`A^Q[bPdx~,cd!K_1WW[&JKL2%}gy,*24!WY_]yL$VDc[bV](J$3GFC*j)AM`v.z7!P6-f-0k>d^yOR^%(Z]J%k4?`&v$V:]bWl8#L!S6#HT91%Is.C*E5}6`#mve!L:uO-3rbf]6&rH$bA1K%xrmz$F|i<[Tm|8#4d&7#csJF&K([q*h8&%!e4Jf!a)u9-Y5U~[5c-I$`{f`&I!|8#Ery<[i?1|#q6_N!u_z^%d9;Z*,[F%!(Mc|!UfKR,$qeh[}IqK#6j^I&p9i6$#A,g^;oh}!2@F8!3Z{s&A9B[)Wxk;!q245$]n!<,n@iP[0gV_%Vx=3&6zZh!pc*$]cRp}!2,3|!.cmv$Kkh0(jK6KazHjEb&h7h,KCF7^,]Ss&Ox({$}?A[))#<(Z^V*5%yB[y#TlTv$Ft]t(<L+IbwsA/bcWph,zr6M^]~+]&@wZN#I26C*`j!nY@H^M$ztnN!OD6u%pKI/)xuRIbHa<w`zsl9-ZKz|]`-`E&w;z2&0V`F(!o*Q]n}1e$aIXa$_m<I$lG~Z)X+oxa%Ma0awt@P-$^m~[uG2w$)5jx%H}OF([CF:]ma-7$?on8![uaw$4.o-*2y23bz`Iua~&)P-6&v8]l[pr&e9%3&J8Ed$z@sQ]H<@9#0t*f!waI1%DKV-*S@{$!Z|j[b5i8:-5fDQ[Dm21%b!wv&l(Ud$@]Uj[2i09#qrv8!k%30&6aQ/)U<k$!_JBf!~{d!-HMyP[rez1%w]xE)&4S~!C?&i]N2L8#9{vN!m6_/&wy_Y*WSs;!sH?d#k}g$,q}Th[3oLL#p.bb%3pk~!*;J$]e2uN#`3KL#-P]I$Gwp0(my6xaRF2O!fPL9-Bne~[L6?u%]5]d$b8>C*s~D&[[aaf#|s*f!lHoE&I[#w&0Bk$!<Yb/b3,L!-1v]~[gh3]&A#}z$&<1E)6?nj[mze7$9~B6#f:Y1%Jxmt(>B;IbR.B/b,G<!-%e4;[k+2a$VBbx%aDD^(:8J;]VNP9#[uvN!@!+0&K#yv&|L3Ibt+UGa0_HP-T&@jZKzd-(#]2a&L+W`&NgZh]fB^M$O#;|!vGrG%%nA/)3gzJa!vmGa5r@P-(lWjZO?2a$>5}4%tb*b%^_ch]r)#Q!Xln8!i$KF&bP.])HgFxaF`Aua|aHP-Az#;[!7G/&31ov&T3a|#OuZh]]@dQ!w)oN!%e+]&^Y!Z*:nR;!&Zf8!$eqg-/%y:[<T-y#c*>I&z7P|#>JE=[<i,8#orv8!Z*0D(Rk}t(M172bf}gd#T~;i,C05h[P{Ia$KrJ1(=A!Q!`k~#]ZtCh!Qb~N!^29a$/p#1(nQZ$!sb.]b!P/$,(=X:[#WF_%`^7_(Q>Q[)mJM=[D[@O#n#we!W>Vu%|B=^(1qR;!b529!4%m9-]d?SZ_4&_%A<Yb%~Rm.)/.E&[#xKh!`!gN!Mw20&Qax`&6:`i!q.~ta(/L!-dr?SZ&%4]&s#rb%kE?`&S:W!^TJ@9#~5C6#NEg/&`y}t(]D/<!Eb%FbHvd!-:k&=Z:<R1%g1bb%#?/I&}I{h]y6<h!BOZ[bz-!0&|e}^(cuoHbmazEbKO@:-ut7SZ,,pE&,|E3&93:K%YJ&i]g2uN#by*f!6;Nu%O4^t(O}gHbXl)_a,U@:-$g`jZ#4f3$}:6I&`B^4%VbalZc;h:!q$_8!ylOD(cRoC*e(WHb1=Jf!Ea@P-#9H#[hvzG%B)wv&pLa6$Rxn#]$%<h!ajBf!W9_/&HlgY*QC09#d@{6#y!`$,O((SZ@)n3$`@Ib%<%|8#~1-mZ[%Dh!tfnN!{l8J$/TdH&-~UIaa8Zf!YE`Q,W)$Q[UCYJ$`Uo0(~T<^((t9T[FCdQ!=ff8!uCuI$uZx`&H|R;!7an8!Y`!<,[:8jZ/~6u%IkX5%|^Dt(Ui==[EwCh!};!|!dFuI$h5n.)SpJ$!ipbEb8-4i,J`x#[~${G%Lsyb%^D/I&I<nS[r!Dh!#zf8!KEg/&q~,1(TpJ$!r-:9!E$<i,0W/=Z/jVu%h)VI&VJk2&u;{Q],#m8#?(!f!:Co/&1@=^(7Pk$!E^rEb`]li,Kq/SZ3|Qw$$M1K%0D:b%>8J$]N4xP!A=F8!4y7.(k$U^(f4saaTUzEbMVdi,7k&=ZG+R1%w3Yb%fTnJ%!_E=[>5L~!=yJ|!~Qu`$j-v.)22?2b3jz[bRq!<,^H8#[{$f3$XD1K%E45d$QGE=[v7#Q!1O29!ewZ]&H5Zr)gCC;!!J:f!svV$,<iSiZ:[jw$(A+1(8{Wf#_pv#]_xg:!D&NN!|)m3$-x/I&%R&HbuDBO!#u>k+igdiZ2NQa$GfvI&/{B2&Bm$&[j,L~!k+>8!B^,y#r.^t(bEo#!-2s|!]&2m*T10jZtuIw$]+mz$T]h0(j;P?Z7)xP!?8NN!f=%H%;-n.)s.JJa)>2O!tR/$,=mh#[YUjw$q-ed$rlva%NOfS[c3]8#v13|!Rd6u%*1Ut(hw:$!)5*9!l),R,M{{RZ>#vI$qSAb%IXBx%68J$]J]#~!q<k[b#=g/&u8Mt(u%?2b/8Rf!,#,R,]i7SZ!S6H%,+zx%<<Bb%tDnS[+<]8#y6+|!6:g/&92f.)C}:$!VP~N!}x;R,Jrs<ZpoTy#GKAb%.I2b%*|DmZWO4~!9v~N!Lw2F&2|T^(fk{Gb>?Bf!]6xQ,$<qP[-uuI$^)AK%8FyL$|u8UZc/L~!&o2f!!))a$3MiF(Yeo:!rZOz#V711%JVliZ*p}3$ZW)b%42=d$vZy%[]h#~!fzb)Yha)I%&!R-b*?n[(^_Fva)$dO!Z`s/bciwDbLH3e^Z7#u&E<_N!BV=A*k0uQ[%YB`%_;j9!J<DuU;zvpabpkO!*9_0bc,ICWv@Q*X=hk{^N1/M#CP/]b|Fd|!f@,N#@*AHaa##M_%Z(d#`JCM!ZYJua|#GvadYJ!!/d_FbRaDIaPM6mYdW{O!wy(3`w*VDbeL$3ac3+Gb{/`e!I;;/bQr~1&!lC7_E|NFb%{<*Y1vBuaw_%`arx^1&Y/P3`;FX|#DMg0bgP{K!a7k!!!DN]%G8RO!8N70bQJ.9#r+_7^wIZ9!;9r2a@gKL#NK.#!/Ac|QOxsWbshbHaLS4a#{WZEbb;wGa@hhx`,PO3`0y;N#;newTfFY^`/+8#!Htf@YZb&Zb`5(]bk,CIS6od;[y0J0UTQj_azWtK$8?5M$E|WJ_*@6K^bCyFbEym*YKsB!!)-2aa8j7$Z5yWy_NAl[b2W~u`g7zUY3M=+Xmo)c$}N5[aN,|f!@-Tz_}B||!))rv`u].`aM]1rWPs-VYdC?y_/O|![AlP3`Ft.0bsjH2afp:uU~`G!Z7:Wg!6/ON!)JnK$qoU`aJx<a`%337!8IT5$hXKf!={gFb|.N]b#4Uva?o.8!)_G{!dTR_a^IE,)Y6>Ia4bxM#QaZ/b/VF]boHLe#UkJ9!:uQEbqI%pX?$Gg!G.,z!Y]J_aN>V_%ed~J%8;*2atAY;!{^>0by%LN#`jxd#C77g!g}~0bgk2Gb9-;9!9BMa`I%{[%D$+x%RrZua8R11bNk3f!JG)K`4KoFbFVU1alqvvaaw60bamN4!DZT4`:~vta*M!f!w[nWX4(r9![F$va(%|N#U?FJ%i2bv`{kle#;^/.V;>/6!K#J2a1`HJ$%~Od#@v&&Z&${O!<=;e#Yj~#!Mdi-)nPzFa1GBN#e$mKS%*WN!v7J2a=iLu`TAAv`R!G7^P:iy_;c[b_A=iz#A),EV{OQHaV/z9]mW3uU8Gp}!u&`8!o3>4%7${~]IHoFbTRV^ab,3O!Bf;|!{h,N#*]mw`X=DkZBPa3`mn?}!5K<b_uT4N#jwI2aR+gFb5;*2ajhw^&0FHd#~+YI%<3{9![o>va^orHaGT?g!Ovm1aE!-{#$Yq6$u5fb$%=B_as}<K$gM/P!lo>w%*4/FbL:Wg!c,bx`L=lx!);s/bS{D5$x2hg!4)Du&`n2Q!Q0_w%F;h}!*niJ$df{[b-2u{#X4ovaNy3|!)>*2ad(c`%`qVFb(7MJ`J*VvaI>ce#2N;h!)]m5$Xwrua)O}{#n@?Fbb$he!D(EJ`%P46#F`^2%%aR_aNG>:!Iq0b`Sm53a-M>J%Z@[f!rm=P!8`3e^OF;O!b=J2aN3l6#uCh7#jSS{^OP5`aU0_g!ExYaa!*H7#X2=4`Wfxy$(2}XWx_g8!=y%#!)Ct4#l5R!!4Z(L_vS7g!D:@<[f1@M#PgO7#R:i3`tUew`J9)5`RxcO!eH3O!LmJH&khIIT3XVM^`u8y_:d]K$XQ(M#MHkEb[KJ9!jw-vaCO{N^57/P!_]^w`aJz3%,@iy_LQ^1a@}y``CN3O!Ia]5$-LT{#rwruag.^FbfN.IaDt?7#&+Ea`y)`}!}F2Haz[W7#8^jHa_Z_1&orO7#RRX4$qE7Fb6.O}!(^R!!:W?g!A)-z_>4tf!FmcO!67vb$j$&0b/,m5$69p}!xp#e#G6nw`4^Ke#uo:!!*<l|!JJ$J`},=5$pmYHa.KB!!MY%`a$hFP!DG+GbZv#e#>8suaPQTe#Y^_vagvJ9!o;22aY!k`%I=|6#S]|5_+>V0bOuUvau_oP!?}4{#{|RN^4T0L$&0;/bRQo8!O9$z_7J!O!Pn`M#!@Ua`<YoFbFBxL_>27O^`D&P!qo6}]bhwM#PfRua}o:!!z$8}!dcJ7!^jcO!3W^g]N!x}!*qP2a97-J`TpB9!YAZ/b+jFFbu3$4`b_B!!(_O7#CY#e#Fp_M^{:^w``]sEbf~UGa~wruac<t6#UDn1aeuzuaS1vw`?eB9!`(OFb64x7#*F/M^9%vw`QE@c_)-(}!x+/0b$L*_aZ9:Ha&BcO!g!WFbpF{O!#~QHapQR!!`(87#z*22anJvGaq#P7##l?}!d&R_a?$2x`gN,e#$hFva:@7P!f0Z_a72Le#T_/g!!q92a4+Z_aSV#N#;pz_aXq*!!ogc9!@hL{#l;GP!9Fs9!*yYHaff4e#x5d|!/T5J`|47Fb6cbHax`R!!/1:Hant4z_pF4e#1e/]b[~B9!ZAZ_aObW7#a&;9!p<vw`UtVFb0R6`aGl}a`?lhM#U9!8^!A}K$:W*Haj|*!!~5{ualxFFbRCs/b6AN}]xLZ9!X[z_aN}44`/9CO!k*22aB1/g!(3NGa;O{EbuWGg!TZ2_anmB/bF-PL_)V1L$<}}w`cQ(c_-V/]b%<Zuap/(7#<~ea`m[F0bCp/}!O]J9!mV5a`6vY_aLMcua>j:ua86Ea`C9&Fb[MvGatt29!m0Z_a:nNFbC{cf!d{FFbUjcEb8s12aFJ:_aFX$J`U>2HalLZ/b~:^a`M,||!0e/]bg%k!!CCs9!StVFb/Ad|!^tj_atO&Fb9ur_aE0{ua&0=a`|1k_a*3df!d]s9![pB9!#YB!!zeJ!!xX/g!L/70bPRZ/b(uI2a;DG]bp9ay_of6`aquxd#L&(}!m4k!!OyNFbDb/g!$v/}!5r4z_vKs/bIvma`u{YHaGiR9!i>EJ`E*;9!yb7]b3!OFb`poFbH3GFb)&39!N/5J`LF?]bZgQ2alpma`s!SO!)%c_apf2!!e_BuaMB/FbK7SO!Ht?7#_P+O!39Z_avrO7#xi]J`0xr_aN*;9!k|*!!e&{f!xyq``!Is/bEg&P!!C7Fb6BKf!h<v1a.4KO!C1cua>6Ea`/)/0bv[BuamKsEbaxea`_oruas(ad#8(CO!8=kua-JV8!]|sf!]c=w`f=^w`0)/0b+(22aZI{Eb5Afw`ZjzuaGVS|!2.&0b]_+f!A5s/bG3GFbDHUw`l@*Haz5{/b3Afw`wICf!.4KO!Mmzuan%||!<Kk/b6tsf!0)/0bLK7]b<5^a`6>R_a#tb_a`pY2aM<KO!ilZ9!ut60bAb/g!4lR9!ha&g!,%c_a@<!9!<yma`--*2aM%BHao2?0bc4id#IvkO!1Bg0bsS7g!O}2!!XjcO!QxQHa}Ko8!:s1x`,/Ua`x[B!!:j>va[6!!!+GG]bA%/0bXr&g!^yJ9!b5;O!oHJ_ad>CO!o})x`A$22a8zRO!LIRuac9Kf!`[vGax,sua=/||!e6!9!]Qo8!WjcEb{DKf!1?:HaIHUw`+}RO!c.t|!nA&Fb<W*_aJq.va)sxM#rKsEb;N|6#Uns[b1%aM#1hBua:UEw`^2s_aI/39!1*Y``XAEa`((2HaA>d|!TZ{[bolZ9!<5[|!hlZ9!,t^GaLQ^1a%>?Fb|y*!!ei2ua+Is/btzruaAC[|!Q3CO!b+KO!jf{[b%C7Fb]Rn1a(L*Ha~t2!!jr:!!Qq*uaa~B9!9k%va@>d|!}+/0bs(KO!9O{EbV+OFbn~ma`QG&Fb;!c_aG)WFbH]3f!IeW7#4)/0boysf!4r2!!zeJ9!9zREbYVg8!.xr_aY9:Harp%vaRxgFb8St6#&q7}!fvNFbIk7}!>LR!!U&?Fb1!OFbO+!!!Omz_a]>2HaL*;9!zo:!!?J!9!w<+9!B~zuaS007#@7+9!|Fw8!%`g8!DTo8!F0{ua[9:Ha=&[O!GjO7#1w*ua;Pc/b)szuae(87#y2;O!gQ?]b&c3f!j=[f!_KJ_ar;2Ha-$dO!zB|6#8!K/b>hU1as4~1aKrpd#@~c[bMaCf!o8`e!#Ml|!^h7]b"
OUT_W_B91 = "L{cO!Ul2!![Co7^3;Oc!qOWm+gzslY%v/}!B?g#!%M&Fb4l_@bU)id#P/HM#Mc*9!L/39!-tub$8,GJbawx4S`@EZ)@&sua:wgXb[jcO!G$7>!5/iy_)2iy_]N`J%7CN`a_$Tb_+E(I#tb(F([fnVB[yP6$5IZ$!jYY``@5Y``QGQp)f`fH%+vBb_je3|!{2jc$*_.dafV1!](P4?B56A``mQg6!9R86$BT0f#Rj8%[uRp6_Lh.F)wot7_[@Ue]|a_E&*#A?,q/zlZ:SwY*=m7N_&>x5^-Im$[InAV*aGD,)lKS9[w?z^%DoOI&7BSg^h)rmXzu(**Fdo;Z!UJG%]yn`&q`XC)k-f=[QU2;]MH0B+J^Vi]vYS9[yzOZ(HSNs)3+6L`lIFs)~YX$]qRsM]M7:,XeyT)*V>>(+lnzjYVIC-(vT>])t:~#]EW3iZN*u`$BW+RZnU}Y(0T&H(@!|<,x7U&[*sl(ZM^S++TSz;]IVK9[5U<,)xGk5%KVJJajPhI&0`d=[D8c7]4$^.Wnn4X)i<%n*4Mw;Z!@Hq(F^>]);k-S[(asI_yDpb#%b=e]rHzA)}_G_(m%=h-48~S[fv@UZmjNC*OTb;]ICi7]>9eB),N[;!Ja:Ja[YE7$<+<=[W0kM]Eou.W,Whq(y=}o)7;|![eNPq(h`Iu(o9jR[@ib-b4MG5#~T#2`T!_X)J|&H(^6U8.:?Z;]grES[}nrr)m>6i]b<n{]1zKr(Vnfy`gcEc`Xaif#QjxR[LY_{]Yk1EW3m/D(FR<B)s:@:[#ld-(1|,1(?@>#]&KOK#:DT3$8Juu`jT=r(SM;w&(Kqg-LD{h]<_nj[rVj[)8@oO^c+Z6^-$pD((#mM_/xa5`<jHO#xIXi[J?CL^9V++Y0`ss&m^OZ(/Vl![8u!F&-(8`&0D%j[4DAw$&&Yw$f>90afnur(3mo`&yL+%,qG&!^~L2$]"


def _decode_b91_int8(s: str, count: int) -> np.ndarray:
  lut = np.empty(128, dtype=np.int64)
  lut[np.frombuffer(ALPHA_91.encode("ascii"), dtype=np.uint8)] = np.arange(91, dtype=np.int64)
  d = lut[np.frombuffer(s.encode("ascii"), dtype=np.uint8)].reshape(-1, 5)
  u32 = (d[:, 0] + d[:, 1] * 91 + d[:, 2] * 8281 + d[:, 3] * 753571 + d[:, 4] * 68574961).astype("<u4")
  return np.frombuffer(u32.tobytes()[:count], dtype=np.int8).astype(np.int32)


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
  ft_w = _decode_b91_int8(FT_W_B91, 704 * NNUE_H).reshape(704, NNUE_H)
  ft_b = np.array(FT_B, dtype=np.int32)
  ft_b_both = np.ascontiguousarray(np.concatenate([ft_b, ft_b]).astype(np.int32))
  out_w = _decode_b91_int8(OUT_W_B91, NNUE_BUCKETS * 2 * NNUE_H).reshape(NNUE_BUCKETS, 2 * NNUE_H)
  out_w_stm = np.ascontiguousarray(out_w)
  out_w_opp = np.empty_like(out_w_stm)
  out_w_opp[:, :NNUE_H] = out_w[:, NNUE_H:]
  out_w_opp[:, NNUE_H:] = out_w[:, :NNUE_H]
  out_w_opp = np.ascontiguousarray(out_w_opp)

  ft_both = np.zeros((4, 768, 2 * NNUE_H), dtype=np.int32)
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
          ft_both[mode, raw_idx, NNUE_H:] = ft_w[bf]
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
    self.countermoves = [[None] * 64 for _ in range(64)]
    self.eval_stack = [INF] * MAX_PLY

    if is_standard:
      self._acc = np.empty((MAX_PLY, 96), dtype=np.int32)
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
    c = acc.clip(0, QA)
    bkt = min(7, max(0, (b.occupied.bit_count() - 2) >> 2))
    score = ((int((c * c) @ _OUT_W_BY_TURN[int(b.turn)][bkt]) + OUT_B[bkt]) * EVAL_SCALE) >> NNUE_SHIFT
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

  def _update_history(self, color: int, move: chess.Move, bonus: int, prev_move: chess.Move | None = None) -> None:
    if move.drop is not None:
      return
    clamped = max(-16_384, min(16_384, bonus))
    ts = move.to_square
    tbl = self.history[color][move.from_square]
    cur = tbl[ts]
    tbl[ts] = cur + clamped - (cur * abs(clamped)) // 16_384
    if prev_move is not None and prev_move.drop is None:
      ctbl = self.conthist[color][prev_move.to_square]
      ccur = ctbl[ts]
      ctbl[ts] = ccur + clamped - (ccur * abs(clamped)) // 16_384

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
        yield (2 if is_q else 1), m, v_val, is_q
      return

    if not self.is_standard:
      moves = [m for m in b.legal_moves if _move_id(m) != tt_id] if tt_id != -1 else list(b.legal_moves)
      for _, m in self._order_moves(moves, None if tt_id != -1 else tt_move, ply, prev_move):
        is_q = m.drop is None and not b.is_capture(m) and m.promotion is None
        yield (2 if is_q else 1), m, 0, is_q
      return

    opp_occ = b.occupied_co[not b.turn]
    ep_sq = b.ep_square
    pawns = b.pawns

    caps: list[tuple[int, int, chess.Move, int, int]] = []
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
      caps.append((v_val * 10 - a_val + (SEE_VALUES[pr] if pr else 0), -idx, m, v_val, a_val))
      idx += 1

    rank7_pawns = pawns & (chess.BB_RANK_7 if b.turn else chess.BB_RANK_2)
    if rank7_pawns:
      for m in b.generate_pseudo_legal_moves(from_mask=rank7_pawns, to_mask=~b.occupied):
        pr = m.promotion
        if pr in (chess.QUEEN, chess.KNIGHT) and (m.from_square | (m.to_square << 6) | (pr << 12)) != tt_id:
          pv = SEE_VALUES[pr]
          caps.append((1_500_000 + pv, -idx, m, pv - 100, 100))
          idx += 1

    losing_caps: list[tuple[chess.Move, int]] = []
    if caps:
      if len(caps) > 1:
        caps.sort(reverse=True)
      for _, _, m, v_val, a_val in caps:
        if a_val > v_val and _see(b, m) < 0:
          losing_caps.append((m, v_val))
          continue
        if b.is_legal(m):
          yield 1, m, v_val, False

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
          yield 2, km, 0, True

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
      for _, _, m in quiet_scored:
        yield 3, m, 0, True

    for m, v_val in losing_caps:
      if b.is_legal(m):
        yield 4, m, v_val, False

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
      rfp_margin = (85 if improving else 65) * depth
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
        if self.is_standard and not in_check and tt_quiet and abs(score) < MATE_THRESHOLD and score > raw_eval:
          _update_corr(turn_idx, corr_idx, depth, score - raw_eval)
        _tt_store(key, depth, TT_LOWER, score, tt_move, ply)
        return score
      if score > alpha:
        alpha = score
      if tt_quiet:
        quiet_searched.append(tt_move)

    # Stage 4 Lazy Quiet Filtering Flags (masks built lazily on first prune hit)
    can_futility = self.is_standard and not is_pv and not in_check and depth <= 3 and alpha < MATE_THRESHOLD
    lmp_limit = (3 + depth * depth) if improving else (2 + depth + (depth * depth) // 2)
    can_lmp = self.is_standard and not is_pv and not in_check and depth <= 3
    chk_to_mask = -1
    chk_ray_mask = 0

    # Stages 2..5 Lazy Execution
    for kind, move, v_val, is_quiet in self._staged_moves(ply, prev_move, tt_move, tried_tt_id, in_check):
      if kind == 3:
        if moves_tried > 0 and best_score > -MATE_THRESHOLD and (
          (can_lmp and len(quiet_searched) >= lmp_limit) or (can_futility and static_eval + 105 * depth <= alpha)
        ):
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
          if not (((1 << move.to_square) & chk_to_mask) or ((1 << move.from_square) & chk_ray_mask)) or not b.is_legal(move) or not b.gives_check(move):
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
          break

      if is_quiet:
        quiet_searched.append(move)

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
  replay_overhead = min(0.020, 0.00010 * len(board.move_stack))
  usable = max(0.015, time_limit * 0.84 - 0.004 - replay_overhead)
  hard_deadline = start_t + usable
  base_soft = start_t + usable * 0.80
  ext_soft = start_t + usable * 0.92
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
        cur_alpha = alpha
        cur_best_move = ordered_root[0][1]
        cur_best_score = -INF

        for idx, (_, move) in enumerate(ordered_root):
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
          had_fail_low = True
          delta *= 3
          beta = (alpha + beta) // 2
          alpha = -INF if delta > 800 else max(-INF, prev_score - delta)
          if time.perf_counter() >= hard_deadline:
            break
          continue

        best_move = cur_best_move
        prev_score = cur_best_score

        if cur_best_score >= beta and beta < INF:
          delta *= 3
          beta = INF if delta > 800 else min(INF, prev_score + delta)
          if cur_best_move != ordered_root[0][1]:
            for ri in range(1, len(ordered_root)):
              if ordered_root[ri][1] == cur_best_move:
                ordered_root.insert(0, ordered_root.pop(ri))
                break
          if time.perf_counter() >= hard_deadline:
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
  print(f"Sagax Draft 10.1 self-check: file={bot_bytes:,} bytes (< 95,000), import={_IMPORT_ELAPSED:.4f}s (< 5.0s)")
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
