#pragma once
// Weighted split initialization followed by Lloyd iterations. The tree
// accelerates assignment without changing the nearest-center rule.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

template<int D> struct Book {
    using Row=std::array<float,D>;
    struct Item{Row p; float w;};
    struct Cluster{
        double w=0;
        std::array<double,D> m{},v{};
        void add(Item a){
            w+=a.w;
            for(int i=0;i<D;i++){double d=a.p[i];m[i]+=a.w*d;v[i]+=a.w*d*d;}
        }
        Row mean(){
            Row x{};
            for(int i=0;i<D;i++)x[i]=float(m[i]/w);
            return x;
        }
        double sse(int i){return w?std::max(0.,v[i]-m[i]*m[i]/w):0.;}
    };
    std::vector<Row> centers;
    std::vector<Item> data;
    std::vector<int> idx;
    struct Cell{
        float plane; int axis,lo,hi;
    };
    std::vector<Cell> cells;
    int build(int lo,int hi){
        int id=int(cells.size());
        cells.push_back({});
        Cell n{};
        if(hi-lo<=12){n.axis=-1;n.lo=lo;n.hi=hi;}
        else {
            Cluster c;
            for(int j=lo;j<hi;j++)c.add({centers[idx[j]],1});
            int best=0;
            for(int i=1;i<D;i++)if(c.sse(i)>c.sse(best))best=i;
            int mid=(lo+hi)/2;
            std::nth_element(idx.begin()+lo,idx.begin()+mid,idx.begin()+hi,[&](int a,int b){
                float x=centers[a][best],y=centers[b][best];return x==y?a<b:x<y;
            });
            n.plane=centers[idx[mid]][best];n.axis=best;
            n.lo=build(lo,mid);n.hi=build(mid,hi);
        }
        cells[id]=n;
        return id;
    }
    void init(){
        cells.clear();idx.resize(centers.size());
        for(size_t i=0;i<centers.size();i++)idx[i]=int(i);
        build(0,int(idx.size()));
    }
    void visit(const Row& y,int id,int& sel,float& dist)const{
        while(true){
            Cell n=cells[id];
            if(n.axis<0){
                for(int j=n.lo;j<n.hi;j++){
                    int pos=idx[j];auto& pt=centers[pos];float d=0;
                    for(int i=0;i<D;i++){float z=y[i]-pt[i];d+=z*z;}
                    if(d<dist||(d==dist&&pos<sel)){dist=d;sel=pos;}
                }
                return;
            }
            float e=y[n.axis]-n.plane;
            int a=e>0?n.hi:n.lo,b=e>0?n.lo:n.hi;
            visit(y,a,sel,dist);
            if(e*e>dist)return;
            id=b;
        }
    }
    int search(const Row& y)const{
        float d=1.e9f;int k=-1;
        visit(y,0,k,d);
        return k;
    }
    // For sparse deterministic probes, audit every prototype, including ties.
    void check(const Row& y,int k)const{
        int best=-1;
        double d=1.e30;
        for(size_t i=0;i<centers.size();i++){
            double t=0;
            for(int j=0;j<D;j++){
                double a=double(y[j])-centers[i][j];t+=a*a;
            }
            if(t<d){best=int(i);d=t;}
        }
        if(best==k)return;
        double err=0;
        for(int j=0;j<D;j++){double a=double(y[j])-centers.at(k)[j];err+=a*a;}
        if(err>d*(1.+1.e-5)+1.e-18)throw std::runtime_error("nearest center");
    }
    void learn(int bits){
        if(data.empty())throw std::runtime_error("no nonempty records");
        Cluster init0;
        std::mt19937 rng(42);
        for(auto& p:data)init0.add(p);
        std::vector<Cluster> s(1,init0);
        centers.emplace_back(init0.mean());
        for(int h=1;h<=bits;h++){
            int m=int(centers.size());
            for(int k=0;k<m;k++){
                int axis=0;
                for(int i=1;i<D;i++)if(s[k].sse(i)>s[k].sse(axis))axis=i;
                float delta=s[k].w?.65f*float(std::sqrt(s[k].sse(axis)/s[k].w)):0;
                Row r=centers[k];r[axis]+=delta;centers[k][axis]-=delta;
                centers.emplace_back(r);
            }
            for(int it=0;it<(h==bits?12:3);it++){
                init();s.assign(centers.size(),{});
                for(auto& p:data)s[search(p.p)].add(p);
                for(int k=0;k<2*m;k++){
                    if(s[k].w)centers[k]=s[k].mean();
                    else centers[k]=data[rng()%data.size()].p;
                }
            }
        }
        init();
    }
};
