% 加载数据
load('diff_phases.mat');

% 显示第一层相位 (傅里叶平面的高通滤波器 + 相位调制)
figure;
imagesc(phase_layer1);
colormap(jet); % 或者使用 colormap(gray)
colorbar;
title('Layer 1 Phase (0 to 2\pi)');
axis image off;

% 显示第二层相位 (实空间的波前校正层)
figure;
imagesc(phase_layer2);
colormap(jet);
colorbar;
title('Layer 2 Phase (0 to 2\pi)');
axis image off;