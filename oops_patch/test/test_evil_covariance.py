"""Compile the actual Ritz export and EVIL analysis/spectral loop in fixtures.

No IFS build is required. Linear algebra fixtures also check the deterministic
diagonal including non-commuting preconditioning and auxiliary coupling.
"""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

PATCH = Path(__file__).resolve().parents[1]

COMMON = r'''
#include <algorithm>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#define ASSERT(x) assert(x)
#define ABORT(x) throw std::runtime_error(x)
namespace eckit {
struct Configuration {
 std::map<std::string,double> numbers;
 std::map<std::string,std::string> strings;
 bool has(std::string key)const{return numbers.count(key)||strings.count(key);}
 double getDouble(std::string key,double fallback) const {
  auto it=numbers.find(key);return it==numbers.end()?fallback:it->second;
 }
 int getInt(std::string key,int fallback) const {return getDouble(key,fallback);}
 std::string getString(std::string key) const {return strings.at(key);}
};
struct LocalConfiguration:Configuration {
 LocalConfiguration()=default;
 LocalConfiguration(const Configuration &c):Configuration(c){}
 LocalConfiguration(const Configuration &c,std::string):Configuration(c){}
};
namespace mpi {
struct Comm {int rank() const{return 0;} int size() const{return 1;}
 template<class T>void broadcast(T&,int)const{}};
const Comm& comm(){static Comm c;return c;}
}
}
namespace util {
template<class T> const T& full_precision(const T &v){return v;}
template<class T> struct LogbookWriter {LogbookWriter(std::string,const T&) {}};
template<class T> void seekAndReplace(eckit::LocalConfiguration& c,std::string key,T value,int){
 if(key=="%iteration%")c.numbers["index"]=value;
}
void seekAndReplace(eckit::LocalConfiguration&,std::string,std::string){}
void setMPI(eckit::LocalConfiguration&,int){}
}
struct Log {
 static std::ostream &trace(){return std::cout;}
 static std::ostream &info(){return std::cout;}
 static std::ostream &test(){return std::cout;}
};
struct Vec {
 std::vector<double> data=std::vector<double>(3,0.);
 Vec()=default;
 Vec(const Vec& v,bool copy=true):data(v.data){if(!copy)zero();}
 void zero(){std::fill(data.begin(),data.end(),0.);}
 Vec& operator*=(double x){for(auto &v:data)v*=x;return *this;}
 Vec& operator+=(const Vec& v){axpy(1.,v);return *this;}
 void axpy(double x,const Vec& v){for(size_t i=0;i<data.size();++i)data[i]+=x*v.data[i];}
 void schur_product_with(const Vec& v){for(size_t i=0;i<data.size();++i)data[i]*=v.data[i];}
 double dot_product_with(const Vec& v)const{double s=0;for(size_t i=0;i<data.size();++i)s+=data[i]*v.data[i];return s;}
 void write(const eckit::Configuration& c)const {
   std::ofstream f("vector_"+std::to_string(int(c.numbers.at("index"))));
   f<<std::setprecision(17)<<data[0]<<" "<<data[1]<<" "<<data[2];
 }
};
double dot_product(const Vec&a,const Vec&b){double s=0;for(size_t i=0;i<a.data.size();++i)s+=a.data[i]*b.data[i];return s;}
'''


class CompiledContracts(unittest.TestCase):
    def test_linearization_restores_input_first_guess_before_building_operators(self):
        source = (PATCH / "src/oops/runs/EvilUpdate.h").read_text()
        block = source.split("    // Initialize first guess from background\n", 1)[1].split(
            "    // Setup variance reduction\n", 1)[0]
        fixture = r'''
struct Guess {
 double state=1.,modelAux=2.,obsAux=3.;
 Guess()=default;
 Guess(const Guess&)=default;
 void read(const eckit::Configuration&){state=11.;modelAux=12.;obsAux=13.;}
};
struct Background {Guess getBackground()const{return Guess();}};
struct Cost {
 Background jb()const{return Background();}
 Guess linearized;
 template<class P>void linearize(const Guess& guess,const eckit::Configuration&,P&){linearized=guess;}
};
template<class S>struct PostProcessor {};
struct Config:eckit::Configuration {
 int iteration=0;
 void get(std::string,std::vector<eckit::LocalConfiguration>& iterations)const{
  eckit::LocalConfiguration value;value.numbers["iteration"]=iteration;iterations={value};
 }
};
void run(Cost* J,const Config& fullConfig,const eckit::Configuration& evilConfig){
 using CtrlVariable_=Guess;using State_=Guess;
''' + block + r'''
}
int main(){
 Cost cost;Config config;eckit::Configuration evil;
 run(&cost,config,evil);assert(cost.linearized.state==1.);
 config.iteration=2;
 bool rejected=false;try{run(&cost,config,evil);}catch(const std::runtime_error&){rejected=true;}
 assert(rejected);
 evil.numbers["linearization first guess"]=1.;
 run(&cost,config,evil);
 assert(cost.linearized.state==11.&&cost.linearized.modelAux==12.&&cost.linearized.obsAux==13.);
}
'''
        self.compile_run(fixture)

    def compile_run(self, source):
        compiler = shutil.which("c++")
        if not compiler:
            self.skipTest("C++ compiler required")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "test.cc").write_text(COMMON + source)
            result = subprocess.run([compiler, "-std=c++14", "-Wall", "-Wextra",
                                     "test.cc", "-o", "test"], cwd=root,
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            result = subprocess.run([str(root / "test")], cwd=root,
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            return {p.name: p.read_text() for p in root.glob("vector_*")}, root.joinpath("evals").read_text() if root.joinpath("evals").exists() else ""

    def test_ritz_residual_rejection_compact_numbering_and_precision(self):
        header = (PATCH / "src/oops/assimilation/RitzPairs.h").read_text()
        header = re.sub(r'^#include.*$', '', header, flags=re.M)
        fixture = r'''
namespace oops {
void TriDiagSpectrum(const std::vector<double>&,const std::vector<double>&,
 std::vector<double>& evals,std::vector<std::vector<double>>& evecs){
 // All vectors orthonormal. Middle sorted Ritz pair has excessive residual.
 evals={1.2345678901234567,2.,4.};
 evecs={{1.,0.,0.},{0.,0.,1.},{0.,1.,0.}};
}
}
''' + header + r'''
int main(){
 oops::RitzPairs<Vec> pairs;
 pairs.alphas()={2.,100.,3.}; pairs.betas()={0.,0.,0.4};
 for(int i=0;i<4;++i){auto v=std::make_shared<Vec>();if(i<3)v->data[i]=1.;pairs.vVEC().push_back(v);}
 eckit::Configuration conf;
 conf.numbers["ritz tolerance"]=.1; conf.strings["eigenvalues"]="evals";
 pairs.process(conf,"control");
}
'''
        vectors, values = self.compile_run(fixture)
        self.assertEqual(set(vectors), {"vector_1", "vector_2"})
        self.assertEqual([float(v) for v in values.split()], [4., 1.2345678901234567])
        self.assertEqual(vectors["vector_1"], "0 1 0")
        self.assertEqual(vectors["vector_2"], "1 0 0")

    def test_analysis_frozen_while_lanczos_continues(self):
        header = (PATCH / "src/oops/assimilation/SQRTPLanczosEVILMinimizer.h").read_text()
        solve = re.search(r'template <typename MODEL>\ndouble SQRTPLanczosEVILMinimizer<MODEL>::solve.*?\n}\n', header, re.S).group()
        fixture = r'''
struct Matrix {
 void multiply(const Vec&a,Vec&b)const {b=a; for(size_t i=0;i<b.data.size();++i)b.data[i]*=double(i+1);}
 void computeDiagnostics(const std::vector<double>&,bool)const {}
};
struct Prec {
 void changeResolution(){}
 void postprocess(const Matrix&,const Matrix&,const Vec&,size_t){}
 void inverseMultiplySqrt(const Vec&a,Vec&b)const {b=a;b*=.5;}
 template<class V> void update(const V&,const std::vector<double>&,const std::vector<double>&){}
};
struct Pairs {
 std::vector<std::shared_ptr<Vec>> vectors;
 std::vector<double> a,b;
 auto &vVEC(){return vectors;} Vec &vVEC(size_t i){return *vectors.at(i);}
 auto &alphas(){return a;} auto &betas(){return b;}
 void process(const eckit::Configuration&,std::string){assert(a.size()>=2);}
};
void TriDiagSolve(const std::vector<double>&,const std::vector<double>&,
                 const std::vector<double>&,std::vector<double>&){throw std::runtime_error("solution must be frozen");}
template<class M> struct SQRTMinimizer {
 bool linfoConv_=false,lclassicChaVar_=false;
 size_t ninner_=3,ninnerMin_=1,outerIteration_=1,lastOuterIteration_=1;
 double gnreduc_=100.,costJ0Jb_=0.,costJ0JoJc_=100.;
 std::unique_ptr<Vec> gradJb_{new Vec};
};
template<class M> struct SQRTPLanczosEVILMinimizer:SQRTMinimizer<M> {
 using CtrlVec_=Vec;using Jbmat_=Matrix;using UtHtRinvHU_=Matrix;
 eckit::Configuration conf_;
 std::unique_ptr<Prec> lmp_{new Prec};
 Pairs ritzPairs_;
 std::vector<double> eig_;
 std::vector<std::string> soft_error_messages_;
 // A zero legacy preconditioned cost must not be used for information convergence.
 double costJ0_=100.,costJbCurrentMinPrecSpace_=0.;
 int costCalls=0;
 Vec accepted;
 double solve(Vec&,Vec&,const Matrix&,const Matrix&);
 void setupQuadCost(double,double){}
 void calcQuadCost(const Vec&,const Vec&,const Vec& ds,const Vec&,const Vec&,bool){
  assert(++costCalls==1);accepted=ds;
 }
 bool calcRitzInformation(){eig_.push_back(1.);return false;}
 void printQuadCost(size_t){} void printRitzInformation(size_t){} void releaseResources(){}
};
''' + solve + r'''
int main(){
 for (bool information : {false, true}) {
 SQRTPLanczosEVILMinimizer<int> solver;
 solver.linfoConv_=information;
 solver.conf_.numbers["spectral minimum iterations"]=2;
 solver.conf_.numbers["number of ritz pairs"]=2;
 Vec dv,rr;rr.data={1.,2.,3.};Matrix matrix;
 double reduction=solver.solve(dv,rr,matrix,matrix);
 assert(reduction<100.);assert(solver.costCalls==1);
 assert(solver.ritzPairs_.a.size()==2);
 for(size_t i=0;i<3;++i)assert(dv.data[i]==solver.accepted.data[i]);
 }
}
'''
        self.compile_run(fixture)

    def test_deterministic_diagonal_with_noncommuting_preconditioner(self):
        source = (PATCH / "src/oops/runs/EvilUpdate.h").read_text()
        addition = re.search(r'    auto addDiagonal = .*?\n    };', source, re.S).group()
        self.assertIn('addDiagonal(1.0/values[ii]-1.0', source)
        self.assertIn('addDiagonal(1.0/evals[iiter]-1.0', source)
        fixture = r'''
int main(){
 using Increment_=Vec;
 // State map U includes an unobserved auxiliary column (last column zero).
 double U[3][3]={{.3,.1,0.},{.2,.4,0.},{-.1,.5,0.}};
 double p[3]={10.,2.,1.};
 // Full-control Ritz directions mix state and auxiliary coordinates.
 const double c=1./std::sqrt(2.);
 double z[3][3]={{c,0.,c},{0.,1.,0.},{-c,0.,c}};
 double theta[3]={4.,.5,1.}; // Include theta<1: legitimate positive correction.
 std::unique_ptr<Vec> ecvPosterior(new Vec);
 for(int i=0;i<3;++i)for(int j=0;j<3;++j)ecvPosterior->data[i]+=U[i][j]*U[i][j];
''' + addition + r'''
 for(int j=0;j<3;++j){
   Vec direction;for(int i=0;i<3;++i)direction.data[i]=U[i][j];
   addDiagonal(1./p[j]-1.,direction);
 }
 for(int k=0;k<3;++k){
   Vec h;for(int i=0;i<3;++i)for(int j=0;j<3;++j)h.data[i]+=U[i][j]/std::sqrt(p[j])*z[k][j];
   addDiagonal(1./theta[k]-1.,h);
 }
 // Independently form U P^-1/2 T and sum ALL its control columns, including aux.
 double T[3][3]={};
 for(int j=0;j<3;++j)T[j][j]=1.;
 for(int k=0;k<3;++k)for(int i=0;i<3;++i)for(int j=0;j<3;++j)
   T[i][j]+=(1./std::sqrt(theta[k])-1.)*z[k][i]*z[k][j];
 for(int i=0;i<3;++i){
   double expected=0.;
   for(int j=0;j<3;++j){
     double entry=0.;for(int k=0;k<3;++k)entry+=U[i][k]/std::sqrt(p[k])*T[k][j];
     expected+=entry*entry;
   }
   assert(std::abs(ecvPosterior->data[i]-expected)<1.e-14);
 }
 // Identity/no-information update leaves an arbitrary prior exactly unchanged.
 Vec before(*ecvPosterior), direction;direction.data={1.,4.,-3.};
 for(int cycle=0;cycle<100;++cycle)addDiagonal(0.,direction);
 assert(before.data==ecvPosterior->data);
}
'''
        self.compile_run(fixture)

    def test_auxiliary_white_noise_in_relevant_full_control_span(self):
        source = (PATCH / "src/oops/runs/EvilUpdate.h").read_text()
        block = source.split('    // The state marginal also receives white auxiliary-control noise', 1)[1]
        block = block[block.index('    if (filter == "R"'):].split('    // diag(C)', 1)[0]
        fixture = r'''
template<class M> using ModelAuxCtlVec=Vec;
template<class M> using ObsAuxCtlVecs=Vec;
struct Control {
 Vec mod,obs;
 Control(int=0){}
 auto& modVar(){return mod;}const auto& modVar()const{return mod;}
 auto& obsVar(){return obs;}const auto& obsVar()const{return obs;}
 void zero(){mod.zero();obs.zero();}
 void read(const eckit::Configuration& c){
   // Duplicate, nonorthogonal auxiliary directions must not be sampled twice.
   int i=c.numbers.at("index");
   obs.data={1.,double(i),0.};
 }
};
struct Prec {
 std::vector<std::shared_ptr<Control>> vecs;
 const auto& vectors()const{return vecs;}
};
struct Cost {int jb()const{return 0;}};
template<class MODEL>void check(){
 using CtrlVec_=Control;
 auto J=std::make_unique<Cost>();
 auto lmp=std::make_unique<Prec>();
 auto v=std::make_shared<Control>();v->mod.data={1.,0.,0.};lmp->vecs.push_back(v);
 std::string filter="R",solverSpace="control";
 bool explicitRandomization=true;
 size_t niter=3,nens=10000;
 std::vector<Control> dvVec(nens);
 eckit::LocalConfiguration ritzConfTemplate;
 eckit::Configuration evilConfig;
 const auto &comm=eckit::mpi::comm();
''' + block + r'''
 double mean[3]={},cov[3][3]={};
 for(const auto &v:dvVec){
   double d[3]={v.mod.data[0],v.obs.data[0],v.obs.data[1]};
   assert(v.obs.data[2]==0.);assert(v.mod.data[1]==0.);
   for(int i=0;i<3;++i){mean[i]+=d[i];for(int j=0;j<3;++j)cov[i][j]+=d[i]*d[j];}
 }
 for(int i=0;i<3;++i){
   assert(std::abs(mean[i])<1.e-12);
   for(int j=0;j<3;++j)assert(std::abs(cov[i][j]-(i==j?1.:0.))<.06);
 }
}
int main(){check<int>();}
'''
        self.compile_run(fixture)


if __name__ == "__main__":
    unittest.main()
