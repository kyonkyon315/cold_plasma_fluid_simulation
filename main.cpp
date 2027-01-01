#include <vector>
#include <random>
#include "normalization.h"
#include "utils/output_csv.h"

void initialize(std::vector<double>& n, std::vector<double> & n_u, int NX, int NGH, double dx){
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<double> uni_dist(-1., 1.);
    for(int i=0;i<NX;i++){
        n[i+NGH] = Norm::Coef::Ne_tilde * dx;
        n_u[i+NGH] = n[i+NGH] * 0.01*Norm::Coef::c_tilde * uni_dist(gen);
    }
}

enum class Direction {
    L,    // 0
    R    // 1
};

template<Direction D>
double muscl(const std::vector<double>& target_variable, int id){
    static constexpr double kappa = 1./3.;
    static constexpr double b = (3.-kappa)/(1.-kappa);
    double Delta_p = (D==Direction::L ? target_variable[id]-target_variable[id-1]: target_variable[id+2]-target_variable[id+1]);
    double Delta_m = (D==Direction::L ? target_variable[id-1]-target_variable[id-2]: target_variable[id+1]-target_variable[id]);
    
    auto minmod = [](double l,double r){
        return std::max(0., std::min(l, r))
         + std::min(0., std::max(l, r));
    };

    double Delta_p_modified = minmod(Delta_p, b*Delta_m);
    double Delta_m_modified = minmod(Delta_m, b*Delta_p);

    double f_nu = (D==Direction::L ?
        target_variable[id-1] + (Delta_m_modified*(1.-kappa) + Delta_p_modified*(1.+kappa))/4.:
        target_variable[id+1] - (Delta_p_modified*(1.-kappa) + Delta_m_modified*(1.+kappa))/4.);

    return f_nu;
}

double calc_flux_n(const std::vector<double>& n, const std::vector<double>& u, int left_cell_id){
    /*
    ∂n/∂t + ∂(n*u)/∂x = 0
    left_cell_id のセルの右側の境界（left_cell_id+1/2）でのフラックスを求める
    */

    double u_L = muscl<Direction::L>(u,left_cell_id+1);
    double u_R = muscl<Direction::R>(u,left_cell_id);

    double n_L = muscl<Direction::L>(n,left_cell_id+1);
    double n_R = muscl<Direction::R>(n,left_cell_id);

    double Q = std::max(std::abs(u_L),std::abs(u_R));

    return (n_R*u_R + n_L*u_L - Q*(n_R-n_L))/2.;
}


double calc_flux_nu(const std::vector<double>& u, const std::vector<double>& nu, int left_cell_id){
    /*
    ∂(n*u)/∂t + ∂(n*u*u)/∂x = 0
    left_cell_id のセルの右側の境界（left_cell_id+1/2）でのフラックスを求める
    */

    double u_L = muscl<Direction::L>(u,left_cell_id+1);
    double u_R = muscl<Direction::R>(u,left_cell_id);

    double nu_L = muscl<Direction::L>(nu,left_cell_id+1);
    double nu_R = muscl<Direction::R>(nu,left_cell_id);

    double Q = std::max(std::abs(u_L),std::abs(u_R));

    return (u_R*nu_R + u_L*nu_L - Q*(nu_R-nu_L))/2.;
}

void calc_temporal_derivative_n_and_update_j(const std::vector<double>& n, const std::vector<double>&u, std::vector<double>&k, std::vector<double>& j, int NX, int NGH){
    //n[i]=n(xmin+(i-NGH+1/2)*dt)
    //j[i]=j(xmin+(i-NGH)*dt)
    for(int i=0;i<NX;i++){
        double flux_p_half = calc_flux_n(n, u, i+NGH);
        double flux_m_half = calc_flux_n(n, u, i+NGH-1);
        k[i+NGH] = flux_m_half - flux_p_half;
        j[i+NGH] += flux_m_half;
    }
}

void calc_temporal_derivative_nu(const std::vector<double>& u, const std::vector<double>&nu, std::vector<double>&k, int NX, int NGH){
    for(int i=0;i<NX;i++){
        double flux_p_half = calc_flux_nu(u, nu, i+NGH);
        double flux_m_half = calc_flux_nu(u, nu, i+NGH-1);
        k[i+NGH] = flux_m_half - flux_p_half;
    }
}

void calc_u(const std::vector<double>& n, const std::vector<double>&nu, std::vector<double>&u, int NX, int NGH){
    for(int i=0;i<NX;i++){
        u[i+NGH] = nu[i+NGH]/n[i+NGH];
    }
}

void boundary_left(std::vector<double>& x, int NX, int NGH){
    for(int i=0;i<NGH;i++){
        x[i]=x[i+NX];
    }
}

void boundary_right(std::vector<double>& x, int NX, int NGH){
    for(int i=0;i<NGH;i++){
        x[i+NX+NGH]=x[i+NGH];
    }
}

int main(){
    static constexpr int NX = 1000;
    static constexpr int NGH = 2;
    static constexpr double dx = 0.025 * Norm::Param::debye_length / Norm::Base::x0;

    static constexpr double x_min = 0.;
    static constexpr double x_max = dx*NX;
    
    //n[i]=n(xmin+(i-NGH+1/2)*dt)
    //nu[i]=nu(xmin+(i-NGH+1/2)*dt)
    //u[i]=u(xmin+(i-NGH+1/2)*dt)
    std::vector<double> n(NX+2*NGH);
    std::vector<double> nu(NX+2*NGH);
    std::vector<double> u(NX+2*NGH);
    std::vector<double> k(NX+2*NGH);

    //j[i]=j(xmin+(i-NGH)*dt)
    //E[i]=E(xmin+(i-NGH)*dt)
    std::vector<double> j(NX+2*NGH);
    std::vector<double> E(NX+2*NGH);

    static constexpr double dt = 0.01 / Norm::Param::omega_pe / Norm::Base::t0;

    static constexpr double t_start = 0.;
    static constexpr double t_end = 1000.;

    static constexpr int NT = (t_end- t_start)/dt;

    double t = t_start;

    initialize(n, nu, NX, NGH, dx);
    boundary_left(n, NX, NGH);
    boundary_left(nu, NX, NGH);
    boundary_right(n, NX, NGH);
    boundary_right(nu, NX, NGH);

    static constexpr int output_every = 100; // 何ステップごとに書き出すか
    Output::CsvWriter writer("results.csv");

    for(int i=0;i<NT;i++){

        //nu(t) -> nu(t+dt/2.) advection only
        calc_u(n, nu, u, NX, NGH);
        boundary_left(u, NX, NGH);
        boundary_right(u, NX, NGH);

        calc_temporal_derivative_nu(u, nu, k, NX, NGH);
        for(int i=0;i<NX;i++){
            nu[i+NGH] += (k[i+NGH]*dt/dx/2.);
        }
        boundary_left(nu, NX, NGH);
        boundary_right(nu, NX, NGH);

        for(int i=0;i<NX;i++){
            j[i+NGH]=0.;
        }
        //n(t) -> n(t+dt)
        //j(t-dt/2) -> j(t+dt/2)
        calc_u(n, nu, u, NX, NGH);
        boundary_left(u, NX, NGH);
        boundary_right(u, NX, NGH);

        calc_temporal_derivative_n_and_update_j(n, u, k, j, NX, NGH);
        for(int i=0;i<NX;i++){
            n[i+NGH] += (k[i+NGH]*dt/dx);
        }

        //E(t) -> E(t+dt)
        for(int i=0;i<NX;i++){
            E[i+NGH] += Norm::Coef::maxwell_current_coef * j[i+NGH] * dt/dx; //dx で割らないといけない可能性あり
        }
        boundary_left(E, NX, NGH);
        boundary_right(E, NX, NGH);

        //nu(t+dt/2.) -> nu(t+dt) advection only
        calc_u(n, nu, u, NX, NGH);
        boundary_left(u, NX, NGH);
        boundary_right(u, NX, NGH);

        calc_temporal_derivative_nu(u, nu, k, NX, NGH);
        for(int i=0;i<NX;i++){
            nu[i+NGH] += (k[i+NGH]*dt/dx/2.);
        }

        //nu(t+dt/2.) -> nu(t+dt/2. +dt) source term
        
        for(int i=0;i<NX;i++){
            nu[i+NGH] -= n[i+NGH]*dt*(E[i+NGH]+E[i+NGH+1])/2.;
        }


        boundary_left(n, NX, NGH);
        boundary_left(nu, NX, NGH);
        boundary_right(n, NX, NGH);
        boundary_right(nu, NX, NGH);
        t+=dt;

        if((i+1)%output_every==0 || i==NT-1){
            calc_u(n, nu, u, NX, NGH);
            writer.write_snapshot(t, n, nu, u, E, j, NX+2*NGH);
        }
    }

    return 0;
}