/* Reactor of reactor.c in which every rate of the kinetic model is multiplied by exp(g_j), where g_j is output j of a neural network
   with one tanh layer. The inputs of the network are the local temperature and partial pressures, so that the element balances and the
   chemical equilibrium of the kinetic model are kept. Forward sensitivities to the weights are integrated with the trapezoidal rule. */
#include "reactor.c"
#include <string.h>
#define NI 6
#define MH 8
#define MW (MH*(NI+1)+4*(MH+1))
static void netw(int nh,const double*w,const double*ms,double T,double Pb,const double*y,double*g,double*z,double*h){
 z[0]=(T-ms[0])/ms[6];static const int id[5]={0,1,2,4,5};for(int i=0;i<5;i++)z[i+1]=(y[id[i]]*Pb-ms[i+1])/ms[i+7];
 for(int k=0;k<nh;k++){double s=w[k*(NI+1)+NI];for(int i=0;i<NI;i++)s+=w[k*(NI+1)+i]*z[i];h[k]=tanh(s);}
 const double*v=w+nh*(NI+1);for(int j=0;j<4;j++){double s=v[j*(nh+1)+nh];for(int k=0;k<nh;k++)s+=v[j*(nh+1)+k]*h[k];g[j]=s;}}
typedef struct{S_ s;int nh;const double*w,*ms;double Pb;}N_;
static void rhsn(const N_*n,const double*x,double*r,double*z,double*h){double F[7],y[7],f[7],S=0,g[4];F_of(n->s.F0,x,F);for(int i=0;i<7;i++)S+=F[i];for(int i=0;i<7;i++)y[i]=F[i]/S;
 fug(&n->s.q,y,f);rates(n->s.mm,n->s.md,n->s.p,n->s.T,n->s.K,f,n->s.mc,n->s.ma,r);netw(n->nh,n->w,n->ms,n->s.T,n->Pb,y,g,z,h);
 for(int j=0;j<4;j++){double q=g[j]>4?4:g[j]<-4?-4:g[j];r[j]*=exp(q);}}
int simnet(int n,int mm,int md,double tol,const double*p,const double*T,const double*P,const double*F0,const double*mc,const double*ma,const double*K,int nh,const double*w,const double*ms,double*yout,double*dy){
 int bad=0,nw=nh*(NI+1)+4*(nh+1);const double d=1/(2+sqrt(2.)),e32=6+sqrt(2.);static const double NU[7][4]={{-3,1,0,-2},{0,-1,0,-1},{-1,1,0,0},{0,0,1,0},{1,0,-2,1},{1,-1,1,0},{0,0,0,0}};
 for(int e=0;e<n;e++){N_ s={{mm,md,p,K+3*e,F0+7*e,T[e],mc[e],ma[e]},nh,w,ms,P[e]/1e5};prinit(&s.s.q,T[e],P[e],0);
  double x[4]={0},z=0,h=1e-3,hp=0,f0[4],f1[4],f2[4],k1[4],k2[4],k3[4],xt[4],J[4][4],Wm[4][4],zi[NI],hh[MH],zz[NI],h2[MH];int pv[4],st=0;
  static __thread double Sv[MW][4],Gp[MW][4];memset(Sv,0,sizeof Sv);memset(Gp,0,sizeof Gp);rhsn(&s,x,f0,zi,hh);
  while(st++<3000){
   for(int j=0;j<4;j++){double dx=1e-5;for(int i=0;i<4;i++)xt[i]=x[i];xt[j]+=dx;rhsn(&s,xt,f1,zz,h2);for(int i=0;i<4;i++)J[i][j]=(f1[i]-f0[i])/dx;}
   if(dy){const double*v=w+nh*(NI+1);if(hp>0){for(int i=0;i<4;i++)for(int j=0;j<4;j++)Wm[i][j]=(i==j)-hp/2*J[i][j];lu(Wm,pv);}
    for(int q=0;q<nw;q++){double B[4];if(q<nh*(NI+1)){int k=q/(NI+1),i=q%(NI+1);double c=(1-hh[k]*hh[k])*(i<NI?zi[i]:1);for(int j=0;j<4;j++)B[j]=f0[j]*v[j*(nh+1)+k]*c;}
      else{int u=q-nh*(NI+1),j0=u/(nh+1),k=u%(nh+1);for(int j=0;j<4;j++)B[j]=j==j0?f0[j]*(k<nh?hh[k]:1):0;}
      double*S=Sv[q];if(hp>0){double b[4];for(int i=0;i<4;i++)b[i]=S[i]+hp/2*(Gp[q][i]+B[i]);slv(Wm,pv,b);for(int i=0;i<4;i++)S[i]=b[i];}
      for(int i=0;i<4;i++){double a=B[i];for(int j=0;j<4;j++)a+=J[i][j]*S[j];Gp[q][i]=a;}}}
   if(z>=1)break;if(z+h>1)h=1-z;int ok=0;
   for(int rep=0;rep<12;rep++){
    for(int i=0;i<4;i++)for(int j=0;j<4;j++)Wm[i][j]=(i==j)-h*d*J[i][j];lu(Wm,pv);
    for(int i=0;i<4;i++)k1[i]=f0[i];slv(Wm,pv,k1);for(int i=0;i<4;i++)xt[i]=x[i]+0.5*h*k1[i];rhsn(&s,xt,f1,zz,h2);
    for(int i=0;i<4;i++)k2[i]=f1[i]-k1[i];slv(Wm,pv,k2);for(int i=0;i<4;i++){k2[i]+=k1[i];xt[i]=x[i]+h*k2[i];}rhsn(&s,xt,f2,zz,h2);
    for(int i=0;i<4;i++)k3[i]=f2[i]-e32*(k2[i]-f1[i])-2*(k1[i]-f0[i]);slv(Wm,pv,k3);
    double er=0;for(int i=0;i<4;i++){double v=fabs(h/6*(k1[i]-2*k2[i]+k3[i]))/tol;if(!(v<er))er=v;}
    double fac=er==er?0.8*pow(er+1e-8,-1./3):0.1;if(fac>5)fac=5;if(fac<0.1)fac=0.1;
    if(er<=1){ok=1;hp=h;z=z+h>1-1e-14?1:z+h;for(int i=0;i<4;i++){x[i]=xt[i];f0[i]=f2[i];}for(int i=0;i<NI;i++)zi[i]=zz[i];for(int k=0;k<nh;k++)hh[k]=h2[k];h*=fac;break;}
    h*=fac;if(h<1e-13)break;}
   if(!ok)break;}
  if(z<1)bad++;double F[7],S=0;F_of(F0+7*e,x,F);for(int i=0;i<7;i++)S+=F[i];for(int i=0;i<7;i++)yout[7*e+i]=100*F[i]/S;
  if(dy)for(int q=0;q<nw;q++){double dF[7],t=0;for(int i=0;i<7;i++){dF[i]=0;for(int j=0;j<4;j++)dF[i]+=NU[i][j]*Sv[q][j];t+=dF[i];}for(int i=0;i<4;i++)dy[(4*e+i)*nw+q]=100*(dF[i]-F[i]/S*t)/S;}}
 return bad;}
