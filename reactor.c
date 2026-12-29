/* Isothermal, isobaric plug-flow reactor for direct DME synthesis over mixed CZA and gamma-Al2O3.
   Peng-Robinson fugacities, Rosenbrock (ode23s) integration over the extents of four reactions.
   Adsorption constants, checked against the original papers:
     mm=1 Vanden Bussche & Froment 1996 (Table 2); mm=2 Graaf et al. 1990 (Eqs. 31-33);
     mm=3 Graaf et al. 1988 (Eqs. 49-51); md=1 Bercic & Levec 1992 (regression of Table III, Eq. 10, NLR columns). */

#include <math.h>
// species: 0 H2,1 CO,2 CO2,3 DME,4 MeOH,5 H2O,6 N2 ; fugacity in bar
static const double Tc[7]={33.18,132.92,304.19,400.10,512.64,647.13,126.2};
static const double Pc[7]={13.13e5,34.99e5,73.82e5,53.70e5,80.97e5,220.55e5,34.60e5};
static const double om[7]={-0.05,0.066,0.228,0.200,0.564,0.3449,0.0377};
static const double kij[7][7]={{0,0,-0.151,0,0,0,0.037},{0,0,-0.045,0,0,0,0.002},{-0.151,-0.045,0,0,-0.087,0.167,0},{0},{0,0,-0.087,0,0,0,0.043},{0,0,0.167,0,0,0,0.276},{0.037,0.002,0,0,0.043,0.276,0}};
#define R 8.314462
typedef struct{double a[7][7],b[7],T,P;int ideal;}PR;
static void prinit(PR*q,double T,double P,int ideal){q->T=T;q->P=P;q->ideal=ideal;double ai[7];
 for(int i=0;i<7;i++){double k=0.37464+1.54226*om[i]-0.26992*om[i]*om[i];double s=1+k*(1-sqrt(T/Tc[i]));ai[i]=0.45724*R*R*Tc[i]*Tc[i]/Pc[i]*s*s;q->b[i]=0.0778*R*Tc[i]/Pc[i];}
 for(int i=0;i<7;i++)for(int j=0;j<7;j++)q->a[i][j]=sqrt(ai[i]*ai[j])*(1-kij[i][j]);}
static void fug(const PR*q,const double*y,double*f){double Pb=q->P/1e5;
 if(q->ideal){for(int i=0;i<7;i++)f[i]=y[i]*Pb;return;}
 double am=0,bm=0,s[7];for(int i=0;i<7;i++){s[i]=0;for(int j=0;j<7;j++)s[i]+=y[j]*q->a[i][j];am+=y[i]*s[i];bm+=y[i]*q->b[i];}
 double RT=R*q->T,A=am*q->P/(RT*RT),B=bm*q->P/RT,Z=1;
 for(int it=0;it<50;it++){double g=Z*Z*Z-(1-B)*Z*Z+(A-3*B*B-2*B)*Z-(A*B-B*B-B*B*B),d=3*Z*Z-2*(1-B)*Z+(A-3*B*B-2*B),dz=g/d;Z-=dz;if(fabs(dz)<1e-12)break;}
 double L=log((Z+2.414213562*B)/(Z-0.414213562*B)),l1=log(Z-B);
 for(int i=0;i<7;i++){double r=q->b[i]/bm;f[i]=y[i]*Pb*exp(r*(Z-1)-l1-A/(2.828427125*B)*(2*s[i]/am-r)*L);}}
void fugtest(double T,double P,const double*y,double*f){PR q;prinit(&q,T,P,0);fug(&q,y,f);}

// p: lnk(513.15 K),Ea(kJ/mol) for 0,1 CO2 hydrogenation; 2,3 WGS; 4,5 dehydration; 6,7 CO hydrogenation(lnk<-50: off); 8,9 orders CO2,H2 (simple form)
// mm: 0 simple, 1 Vanden Bussche-Froment, 2 Graaf ; md: 0 simple 2nd order, 1 Bercic-Levec
static void rates(int mm,int md,const double*p,double T,const double*K,const double*f,double mc,double ma,double*r){
 double x=(1/T-1/513.15)*1000/R,RT=R*T,e=1e-9;
 double k1=exp(p[0]-p[1]*x),k2=exp(p[2]-p[3]*x),k3=exp(p[4]-p[5]*x),kc=p[6]>-50?exp(p[6]-p[7]*x):0;
 double h=f[0]>e?f[0]:e,co=f[1]>e?f[1]:e,c2=f[2]>e?f[2]:e,M=f[4],W=f[5],D=f[3],Kc=K[0]*K[2];
 double r1,r2,rc=0;
 if(mm==1){double den=1+3453.38*W/h+0.499*exp(17197/RT)*sqrt(h)+6.62e-11*exp(124119/RT)*W;
   r1=k1*(c2*h-M*W/(h*h*K[0]))/(den*den*den); r2=-k2*(c2-co*W*K[2]/h)/den;}
 else if(mm>=2){double a,b,w,sh=sqrt(h);if(mm==2){a=2.16e-5*exp(46800/RT);b=7.05e-7*exp(61700/RT);w=6.37e-9*exp(84000/RT);}else{a=7.99e-7*exp(58100/RT);b=1.02e-7*exp(67400/RT);w=4.13e-11*exp(104500/RT);}
   double den=(1+a*co+b*c2)*(sh+w*W);
   r1=k1*b*(c2*h*sh-M*W/(h*sh*K[0]))/den; r2=-k2*b*(c2*h-co*W*K[2])/den; rc=kc*a*(co*h*sh-M/(sh*Kc))/den;}
 else{ if(p[8]==1&&p[9]==1)r1=k1*(c2*h-M*W/(h*h*K[0])); else r1=k1*15*pow(c2,p[8])*pow(h/15,p[9])*(1-M*W/(h*h*h*c2*K[0]));
   r2=k2*(co*W-c2*h/K[2]); rc=kc*(co*h-M/(h*Kc));}
 double r3;
 if(md==1){double v=1e5/(R*T)*1e-3; double KM=5.397e-4*exp(70560/RT),KW=0.08428*exp(42150/RT);double cm=M*v,cw=W*v,cd=D*v; // kmol/m3
   double g=1+2*sqrt(KM*(cm>0?cm:0))+KW*cw;g*=g; r3=k3*KM*KM*(cm*cm-cw*cd/K[1])/(g*g);}
 else r3=k3*(M*M-D*W/K[1]);
 r[0]=r1*mc;r[1]=r2*mc;r[2]=r3*ma;r[3]=rc*mc;}
static void F_of(const double*F0,const double*x,double*F){ // extents: r1, WGS, dehydration, CO route
 F[0]=F0[0]-3*x[0]+x[1]-2*x[3];F[1]=F0[1]-x[1]-x[3];F[2]=F0[2]-x[0]+x[1];F[3]=F0[3]+x[2];F[4]=F0[4]+x[0]+x[3]-2*x[2];F[5]=F0[5]+x[0]-x[1]+x[2];F[6]=F0[6];}
typedef struct{int mm,md;const double*p,*K,*F0;double T,mc,ma;PR q;}S_;
static void rhs(const S_*s,const double*x,double*r){double F[7],y[7],f[7],S=0;F_of(s->F0,x,F);for(int i=0;i<7;i++){S+=F[i];}for(int i=0;i<7;i++)y[i]=F[i]/S;fug(&s->q,y,f);rates(s->mm,s->md,s->p,s->T,s->K,f,s->mc,s->ma,r);}
static void lu(double a[4][4],int*pv){for(int k=0;k<4;k++){int m=k;for(int i=k+1;i<4;i++)if(fabs(a[i][k])>fabs(a[m][k]))m=i;pv[k]=m;if(m!=k)for(int j=0;j<4;j++){double t=a[k][j];a[k][j]=a[m][j];a[m][j]=t;}
  for(int i=k+1;i<4;i++){a[i][k]/=a[k][k];for(int j=k+1;j<4;j++)a[i][j]-=a[i][k]*a[k][j];}}}
static void slv(double a[4][4],const int*pv,double*b){for(int k=0;k<4;k++){double t=b[k];b[k]=b[pv[k]];b[pv[k]]=t;}for(int i=1;i<4;i++)for(int j=0;j<i;j++)b[i]-=a[i][j]*b[j];for(int i=3;i>=0;i--){for(int j=i+1;j<4;j++)b[i]-=a[i][j]*b[j];b[i]/=a[i][i];}}
double*EXT=0;void setext(double*p){EXT=p;}
int sim(int n,int mm,int md,int ideal,double tol,const double*p,const double*T,const double*P,const double*F0,const double*mc,const double*ma,const double*K,double*yout){
 int bad=0;const double d=1/(2+sqrt(2.)),e32=6+sqrt(2.);
 for(int e=0;e<n;e++){S_ s={mm,md,p,K+3*e,F0+7*e,T[e],mc[e],ma[e]};prinit(&s.q,T[e],P[e],ideal);
  double x[4]={0},z=0,h=1e-3,f0[4],f1[4],f2[4],k1[4],k2[4],k3[4],xt[4],J[4][4],Wm[4][4];int pv[4],st=0;rhs(&s,x,f0);
  while(z<1&&st++<3000){if(z+h>1)h=1-z;
   for(int j=0;j<4;j++){double dx=1e-5;for(int i=0;i<4;i++)xt[i]=x[i];xt[j]+=dx;rhs(&s,xt,f1);for(int i=0;i<4;i++)J[i][j]=(f1[i]-f0[i])/dx;}
   for(int rep=0;rep<12;rep++){
    for(int i=0;i<4;i++)for(int j=0;j<4;j++)Wm[i][j]=(i==j)-h*d*J[i][j];lu(Wm,pv);
    for(int i=0;i<4;i++)k1[i]=f0[i];slv(Wm,pv,k1);for(int i=0;i<4;i++)xt[i]=x[i]+0.5*h*k1[i];rhs(&s,xt,f1);
    for(int i=0;i<4;i++)k2[i]=f1[i]-k1[i];slv(Wm,pv,k2);for(int i=0;i<4;i++){k2[i]+=k1[i];xt[i]=x[i]+h*k2[i];}rhs(&s,xt,f2);
    for(int i=0;i<4;i++)k3[i]=f2[i]-e32*(k2[i]-f1[i])-2*(k1[i]-f0[i]);slv(Wm,pv,k3);
    double er=0;for(int i=0;i<4;i++){double v=fabs(h/6*(k1[i]-2*k2[i]+k3[i]))/tol;if(!(v<er))er=v;}
    double fac=er==er?0.8*pow(er+1e-8,-1./3):0.1;if(fac>5)fac=5;if(fac<0.1)fac=0.1;
    if(er<=1){z+=h;for(int i=0;i<4;i++){x[i]=xt[i];f0[i]=f2[i];}h*=fac;break;}
    h*=fac;if(h<1e-13)break;}
   if(h<1e-13)break;}
  if(z<1)bad++;if(EXT)for(int i=0;i<4;i++)EXT[4*e+i]=x[i];double F[7],S=0;F_of(F0+7*e,x,F);for(int i=0;i<7;i++)S+=F[i];for(int i=0;i<7;i++)yout[7*e+i]=100*F[i]/S;}
 return bad;}
