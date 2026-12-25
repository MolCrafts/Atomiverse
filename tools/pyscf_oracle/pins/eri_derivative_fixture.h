// clang-format off
// Offline fixture reader; no oracle execution. Binary format belongs to
// pin_gaussian_erf_eri_derivatives.py; all quantities in atomic units.
#pragma once
#include "atomiverse/cpu/scf/native_integrals.h"
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace eri_derivative_fixture {
struct Shell {int l;std::array<double,3> xyz;std::vector<double> alpha,coeff;};
struct Block {std::array<int,4> ids;double omega;std::vector<double> values;};
struct Case {
    std::string name;int n;bool spherical;
    std::vector<Shell> shells;std::vector<double> pa,pb,response;std::vector<Block> blocks;
    std::vector<ATV::cpu::scf::native::ShellBlock> descriptors()const {
        std::vector<ATV::cpu::scf::native::ShellBlock> out;int start=0;
        for(const auto& s:shells){int nc=(s.l+1)*(s.l+2)/2;out.push_back({int(s.alpha.size()),s.alpha.data(),s.coeff.data(),{s.xyz[0],s.xyz[1],s.xyz[2]},s.l,nc,start});start+=nc;}
        return out;
    }
};
inline std::vector<Case> read(bool spice=false,bool water=false) {
    std::ifstream f(std::filesystem::path(__FILE__).parent_path()/(water?"eri_derivatives_water.bin":spice?"eri_derivatives_spice.bin":"eri_derivatives.bin"),std::ios::binary);
    auto bytes=[&](void* p,size_t n){if(!f.read(static_cast<char*>(p),n))throw std::runtime_error("invalid derivative fixture");};
    auto uint=[&](){std::uint32_t v;bytes(&v,4);if(v>10000000)throw std::runtime_error("derivative fixture dimension");return int(v);};
    auto vector=[&](size_t n){std::vector<double> v(n);bytes(v.data(),n*8);return v;};
    char magic[8];bytes(magic,8);if(std::string(magic,8)!="ATVDER01")throw std::runtime_error("derivative fixture magic");
    std::vector<Case> records;int count=uint();
    for(int k=0;k<count;++k){Case c;int len=uint();c.name.resize(len);bytes(c.name.data(),len);int ns=uint();c.n=uint();c.spherical=uint();
        for(int i=0;i<ns;++i){Shell s;s.l=uint();int np=uint();bytes(s.xyz.data(),24);s.alpha=vector(np);s.coeff=vector(np);c.shells.push_back(std::move(s));}
        c.pa=vector(size_t(c.n)*c.n);c.pb=vector(size_t(c.n)*c.n);c.response=vector(15*ns);int nb=uint();
        for(int i=0;i<nb;++i){Block b;for(int& id:b.ids)id=uint();bytes(&b.omega,8);b.values=vector(uint());c.blocks.push_back(std::move(b));}
        records.push_back(std::move(c));
    }
    if(f.peek()!=std::char_traits<char>::eof())throw std::runtime_error("trailing derivative fixture data");return records;
}
}
// clang-format on
