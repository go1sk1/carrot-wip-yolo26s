// View state only. Owner proof and the one-time login link never enter the page.
(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  const panel = byId('networkPanel'), vpn = byId('useVpn'), address = byId('vpnAddress');
  if (!panel || !vpn || !address || !navigator.userAgent.includes('CarrotTailscale/1')) return;
  const hint = panel.querySelector('.note');
  const original = hint?.textContent;
  const action = document.createElement('button');
  action.id = 'installTailscale';
  action.type = 'button';
  action.hidden = true;
  action.style.cssText = 'background:#8ce5bd;color:#10261e;border-color:#81e4bc;font-weight:650';
  action.addEventListener('click', () => {
    if (!action.hidden && !action.disabled) location.assign('/__tailscale_setup');
  });
  vpn.before(action);
  const states = {
    absent: ['젯슨에 Tailscale 설치', '젯슨에 인터넷 연결이 필요합니다. 설치 중에는 현재 연결을 유지하세요.'],
    installing: ['설치 중…', '설치가 끝날 때까지 현재 연결을 유지해 주세요.', true],
    starting: ['연결 확인 중…', '젯슨의 Tailscale이 시작되면 주소가 표시됩니다.', true],
    login: ['Tailscale 로그인', '휴대폰 브라우저에서 젯슨을 등록한 뒤 이 화면으로 돌아오세요.'],
    approve: ['기기 승인 대기 중', 'Tailscale 관리자에게 젯슨 기기 승인을 요청하세요.', true],
    error: ['Tailscale 다시 확인', '젯슨의 인터넷 연결과 저장 공간을 확인해 주세요.']
  };
  window.n16Vpn = data => {
    const local = data?.fresh && data.wifi?.includes(location.hostname);
    const ready = !!(data?.fresh && data.vpn?.length);
    const state = local && !ready && Object.prototype.hasOwnProperty.call(states, data.tailscale) ? states[data.tailscale] : null;
    action.hidden = !state;
    vpn.hidden = !!state;
    if (state) {
      action.textContent = state[0];
      action.disabled = state[2] === true;
      address.textContent = state[1];
      if (hint) hint.textContent = '본인 휴대폰 핫스팟에서는 바로 등록합니다. 공유기 Wi-Fi에서는 젯슨 SSD의 S/N을 한 번 확인합니다.';
    } else if (hint) {
      hint.textContent = ready && local ? '휴대폰에서 Tailscale을 켜고 위의 VPN 접속 버튼을 누르세요. 재부팅해도 젯슨 등록은 유지됩니다.' : original;
    }
  };
  const refresh = () => {
    if (!document.hidden && typeof networkStatus === 'function') networkStatus();
  };
  document.addEventListener('visibilitychange', refresh);
  byId('openSettings')?.addEventListener('click', refresh);
  refresh();
})();
