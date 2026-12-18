function simulate(first, n)
  % Independent single-link static snapshots. COST2100 v2.3.5.
  addpath('upstream/matlab');
  scenario='LOS';
  cells=cell(n,1);
  pos=zeros(n,3);
  seeds=zeros(n,1);
  for j=1:n
    seeds(j)=96040000+first+j-1;
    rng(seeds(j),'twister');
    u=[(80+120*rand(1,2)).*sign(rand(1,2)-0.5) 0];
    pos(j,:)=u;
    [ex,st]=get_para('SemiUrban_300MHz',scenario,'Single','Wideband',[275e6,295e6],1,1,[0,0,0],u,[0,0,0]);
    m=round(st.n_c_far*ex.net_radii^2/(st.r_c-st.l_c)^2);
    vt=ones(1,m,2);
    vr=get_VR(vt,ex,st);
    vr=vr(sqrt(sum((vr-u(1:2)).^2,2))<st.r_c,:);
    m=rows(vr);
    assert(m>=2 && st.MS_common==0 && ~st.BSLocal && st.MSLocal);
    vt=ones(1,m,2);
    vt(1,:,2)=1:m;
    cl=get_cluster(vr,vt,ex,st);
    mpc=get_mpc(cl,st);
    bs.idx=1;bs.pos=[0,0,0];bs.VRLOS=get_VRLOS(bs,ex,st);bs.cluster_local=get_cluster_local('BS',1,ex,st);
    ms.idx=1;ms.pos=u;ms.cluster_local=get_cluster_local('MS',1,ex,st);ms.mpc_local=get_mpc(ms.cluster_local,st);
    % Match the original generation order and arithmetic of each split.
    if first <= 20000
      c=get_channel(bs,ms,vt,vr,cl,mpc,struct(),ex,st);
    else
      c=one_link(bs,ms,vr,cl,mpc,ex,st);
      if (first == 20001 || first == 120001) && j <= 5
        ref=get_channel(bs,ms,vt,vr,cl,mpc,struct(),ex,st);
        assert(max(abs([c.h-ref.h;c.h_los-ref.h_los])(:)) < 1e-11);
      end
    end
    assert(all(c.h(1,:)==0));
    p=[c.h(2:end,:);c.h_los];
    assert(all(isfinite(p(:))) && all(p(:,5)>=0) && abs(p(end,6))>0);
    cells{j}=[real(p(:,1)),real(p(:,3)),real(p(:,5)),real(p(:,6)),imag(p(:,6))];
  end
  sizes=cellfun(@rows,cells);
  rays=vertcat(cells{:});
  file=sprintf('build/paths-%05d.mat',first);
  save('-mat-binary',[file,'.tmp'],'sizes','rays','pos','seeds');
  movefile([file,'.tmp'],file,'f');
end
