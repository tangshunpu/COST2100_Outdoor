% Vectorized single-link adaptation of the COST2100 get_channel computation.
% Original get_channel.m copyright (C) 2008 LIU Ling-Feng, ICTEAM, UCL, Belgium
% SPDX-License-Identifier: GPL-3.0-or-later
% See COPYING and https://github.com/cost2100/cost2100
function c = one_link(bs,ms,vr,cl,mpc,ex,st)
  % Single-link COST2100 2.3.5. All VRs are active, one per cluster.
  n = rows(vr);
  assert(numel(cl)==n && numel(mpc)==n && ~bs.cluster_local.active && ms.cluster_local.active);
  loss=calc_pathloss(bs.pos,ms.pos,ex);
  tau0=calc_dist(bs.pos,ms.pos)/ex.c0;
  dist=sqrt(sum((vr-ms.pos(1:2)).^2,2));
  assert(all(dist<st.r_c));
  vis=.5-atan(2*sqrt(2)*(st.l_c+dist-st.r_c)/sqrt(ex.c0/ex.freq*st.l_c))/pi;
  db=vertcat(cl.pos_c_BS)-bs.pos;
  du=vertcat(cl.pos_c_MS)-ms.pos;
  tm=(sqrt(sum(db.^2,2))+sqrt(sum(du.^2,2)))/ex.c0 + [cl.tau_c_link].';
  atten=max(exp(-st.k_tau*(tm-tau0)*1e6),exp(-st.k_tau*(st.tau_b-tau0)*1e6));
  scale=[vis.*sqrt([cl.shadow_f].'.*atten);sqrt(ms.cluster_local.shadow_f)];
  gain=[vertcat(mpc.a_mpc);ms.mpc_local.a_mpc].';
  gain=reshape(gain.*scale.',[],1)*loss;
  db=[vertcat(mpc.pos_BS);ms.mpc_local.pos_BS]-bs.pos;
  du=[vertcat(mpc.pos_MS);ms.mpc_local.pos_MS]-ms.pos;
  [ab,eb,rb]=cart2sph(db(:,1),db(:,2),db(:,3));
  [au,eu,ru]=cart2sph(du(:,1),du(:,2),du(:,3));
  t=(rb+ru)/ex.c0+kron([[cl.tau_c_link].';ms.cluster_local.tau_c_link],ones(st.n_mpc,1));
  phase=-1i*2*pi*ex.freq*t;
  loc=(n*st.n_mpc+1):numel(t);
  phase(loc)=-1i*2*pi*mod(ex.freq*t(loc),1);
  c.h=[zeros(1,6);ab,eb,au,eu,t,gain.*exp(phase)];
  c.h_los=get_channel_los(c,bs,ms,ex,st);
end
