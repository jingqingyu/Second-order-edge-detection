%% matlab_phase_edge_demo.m (final)
% Phase+Amplitude optical simulation + strict OpenCV Laplacian(ksize=5) GT

clear; clc; close all;

%% Paths
phaseAmpMatPath = 'diff_phase_amp.mat';
phaseOnlyMatPath = 'diff_phases.mat';
inputImagePath = '0006.png';

%% Optical parameters (aligned with Python)
M = 420;
L = 5.25e-3;
lambda0 = 632.8e-9;
f_len = 0.4;
z_list = [0.1, 0.4, 0.2, 0.2];

%% Preprocess parameters
inputSize = 256;
binarizeThr = 0.5;
qNorm = 99;

%% GT parameters (aligned with current train/test)
gaussKsize = 15;
gaussSigma = 3.0;

%% Load phase (+ optional amp)
if isfile(phaseAmpMatPath)
    S = load(phaseAmpMatPath);
    fprintf('Loaded: %s\n', phaseAmpMatPath);
elseif isfile(phaseOnlyMatPath)
    S = load(phaseOnlyMatPath);
    fprintf('Loaded: %s\n', phaseOnlyMatPath);
else
    error('Cannot find %s or %s', phaseAmpMatPath, phaseOnlyMatPath);
end

phase1 = S.phase_layer1;
phase2 = S.phase_layer2;
phase_full = phase1 + phase2;
assert(all(size(phase1)==[M,M]), 'phase_layer1 size must be %dx%d', M, M);
assert(all(size(phase2)==[M,M]), 'phase_layer2 size must be %dx%d', M, M);

phase1 = mod(phase1, 2*pi);
phase2 = mod(phase2, 2*pi);
phase3 = mod(phase_full, 2*pi);
imagesc(phase3);
if isfield(S, 'amp_layer1')
    amp1 = S.amp_layer1;
    assert(all(size(amp1)==[M,M]), 'amp_layer1 size must be %dx%d', M, M);
    amp1 = min(max(double(amp1), 0), 1);
    ampSource = 'from mat';
else
    amp1 = ones(M, M);
    ampSource = 'all ones (fallback)';
end



%% Visualize phase and amp
figure('Name','Extracted Masks','Color','w','Position',[80 80 1500 430]);
subplot(1,3,1); imagesc(phase1); axis image off; colorbar; colormap(gca,'turbo'); title('Layer1 Phase (rad)');
subplot(1,3,2); imagesc(phase2); axis image off; colorbar; colormap(gca,'turbo'); title('Layer2 Phase (rad)');
subplot(1,3,3); imagesc(amp1,[0 1]); axis image off; colorbar; colormap(gca,'gray'); title(['Layer1 Amp, ' ampSource]);

%% Input preprocess
img = imread(inputImagePath);
if ndims(img)==3
    img = rgb2gray(img);
end
img = im2double(img);
img = imresize(img, [inputSize inputSize], 'bilinear');
img = img > binarizeThr;

pad = (M - inputSize)/2;
assert(mod(pad,1)==0, 'Padding must be integer');
imgPad = padarray(img, [pad pad], 0, 'both');

%% Lens phase and aperture
[x, y] = meshgrid(linspace(-L/2, L/2 - L/M, M));
r = sqrt(x.^2 + y.^2);
apertureMask = double(r <= (L/2));
k = 2*pi/lambda0;
lensPhase = -k * (x.^2 + y.^2) / (2*f_len);

%% Optical forward (same order as Python)
% u0 -> d1 -> lens+d2 -> layer1(+amp)+d3 -> layer2(phase-only)+d4
u0 = imgPad;
u1 = propagateASM(u0, z_list(1), lambda0, L);

uLens = u1 .* exp(1i*lensPhase) .* apertureMask;
u2 = propagateASM(uLens, z_list(2), lambda0, L);

u2m = u2 .* amp1 .* exp(1i*phase1);
u3 = propagateASM(u2m, z_list(3), lambda0, L);

u3m = u3 .* exp(1i*phase2);
u4 = propagateASM(u3m, z_list(4), lambda0, L);

I_full = abs(u4).^2;
I_full = flipud(fliplr(I_full));
I_crop = I_full(pad+1:end-pad, pad+1:end-pad);
I_pred = normalize_q99(I_crop, qNorm);

%% Strict OpenCV Laplacian(ksize=5) GT
% OpenCV Sobel kernels for ksize=5 are separable:
% smoothing s=[1 4 6 4 1], second derivative d2=[1 0 -2 0 1]
% Laplacian = d2x + d2y
imgBlur = imgaussfilt(double(img), gaussSigma, 'FilterSize', gaussKsize);

s = [1 4 6 4 1];
d2 = [1 0 -2 0 1];

Gxx = conv2(conv2(imgBlur, d2, 'same'), s', 'same');
Gyy = conv2(conv2(imgBlur, s,  'same'), d2', 'same');
lapResp = Gxx + Gyy;

edgeGT = lapResp.^2;
edgeGT = normalize_q99(edgeGT, 99);

%% Show result
figure('Name','Second-Order Edge Detection (Phase+Amp + strict OpenCV Laplacian5)','Color','w','Position',[70 70 1500 430]);
subplot(1,4,1); imshow(img,[]); title('Input (Binarized 256x256)');
subplot(1,4,2); imshow(edgeGT,[]); title('GT (OpenCV Laplacian5)^2');
subplot(1,4,3); imshow(I_pred,[]); title('Optical Output (Crop q99)');
subplot(1,4,4);
fullVis = normalize_q99(I_full, qNorm);
imshow(fullVis,[]); hold on;
plot([1 M M 1 1],[1 1 M M 1],'r--','LineWidth',1); hold off;
title('Full Field 420x420');

cc = corr(I_pred(:), edgeGT(:));
mseVal = mean((I_pred(:)-edgeGT(:)).^2);
fprintf('Correlation(I_pred, GT): %.4f\n', cc);
fprintf('MSE(I_pred, GT): %.6f\n', mseVal);


function out = propagateASM(u, z, lambda0, L)
M = size(u,1);
dx = L / M;
fx = linspace(-1/(2*dx), 1/(2*dx)-1/L, M);
[FX, FY] = meshgrid(fx, fx);
k = 2*pi/lambda0;
A = 1 - (lambda0*FX).^2 - (lambda0*FY).^2;
H = exp(1i*k*z.*sqrt(complex(A,0)));
H = fftshift(H);
U1 = fft2(fftshift(u));
U2 = U1 .* H;
out = ifftshift(ifft2(U2));
end


function out = normalize_q99(x, q)
scale = prctile(x(:), q);
out = x / max(scale, 1e-8);
out = min(max(out, 0), 1);
end
