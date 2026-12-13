%% chay_so_sanh_R2024a.m — Chạy so sánh BlockTrain (bài 1) từ MATLAB R2024a
% Script này GỌI code Python của bài (signed_gate.py), nên kết quả giống hệt bản Python sẽ công bố.
% MATLAB chỉ dùng để điều khiển việc chạy, đọc kết quả, kiểm định và vẽ hình.
%
% Cách dùng:
%   1. Đặt file này trong thư mục code/ (cùng chỗ với signed_gate.py).
%   2. Sửa PYTHON_EXE bên dưới thành đường dẫn python có tensorflow
%      (trong Terminal: conda activate base; which python3).
%   3. Chọn BUOC rồi nhấn Run.
%
% Yêu cầu: MATLAB R2024a; Statistics and Machine Learning Toolbox (cho signrank) nếu có,
% nếu không có thì bỏ qua p-value. Không cần Deep Learning Toolbox.

clear; clc;

%% ---------------- Cấu hình ----------------
PYTHON_EXE = 'python3';   % set to the full path of your Python interpreter if needed
BUOC = "tat_ca";    % "chay_thu" | "chay_that" | "ve" | "tat_ca"
MODE = "seeds";     % "seeds" (5 seed mới) hoặc "lopo" (13 fold)

%% ---------------- Chuẩn bị ----------------
codeDir = fileparts(mfilename('fullpath'));
cd(codeDir);
assert(isfile(fullfile(codeDir, 'signed_gate.py')), 'Không thấy signed_gate.py trong %s', codeDir);
assert(isfile(PYTHON_EXE), 'Không thấy Python tại %s. Sửa PYTHON_EXE.', PYTHON_EXE);

csvName = 'BlockTrain_Option1_Wearable_TimeSeries_606641.csv';
if ~isfolder('input'), mkdir('input'); end
if ~isfile(fullfile('input', csvName))
    src = fullfile(codeDir, '..', '..', csvName);
    assert(isfile(src), 'Không thấy file dữ liệu. Chép %s vào thư mục input/.', csvName);
    copyfile(src, fullfile('input', csvName));
end

st = system(sprintf('"%s" -c "import tensorflow, sklearn, scipy, pandas"', PYTHON_EXE));
assert(st == 0, 'Python thiếu thư viện. Chạy trong Terminal: "%s" -m pip install tensorflow scikit-learn scipy pandas matplotlib', PYTHON_EXE);

runPy = @(args) system(sprintf('"%s" %s', PYTHON_EXE, args), '-echo');

%% ---------------- Chạy ----------------
if any(BUOC == ["chay_thu", "tat_ca"])
    fprintf('\n== Chạy thử (khoảng 2 phút)\n');
    assert(runPy('signed_gate.py smoke') == 0, 'Chạy thử lỗi, xem thông báo ở trên.');
end
if any(BUOC == ["chay_that", "tat_ca"])
    fprintf('\n== Chạy thật, mode = %s (seeds: khoảng 5–6 giờ; lopo: khoảng 12–14 giờ)\n', MODE);
    fprintf('   Dừng giữa chừng thì chạy lại, các seed/fold xong sẽ được bỏ qua.\n');
    assert(runPy(sprintf('signed_gate.py run --mode %s', MODE)) == 0, 'Chạy lỗi.');
    assert(runPy(sprintf('signed_gate.py aggregate --mode %s', MODE)) == 0, 'Tổng hợp lỗi.');
end

%% ---------------- Đọc kết quả ----------------
resDir = fullfile(codeDir, 'runs', "signed_" + MODE);
f = fullfile(resDir, "signed_" + MODE + "_per_unit.csv");
if ~isfile(f)
    assert(runPy(sprintf('signed_gate.py aggregate --mode %s', MODE)) == 0, 'Chưa có kết quả để tổng hợp.');
end
T = readtable(f, 'TextType', 'string');

order  = ["det", "gamma_0", "uatt_hard", "signed_sel", "e2e_u0_mc", "e2e_learn_mc", "e2e_hard_mc"];
labels = ["Mô hình gốc (tất định)", "MC trung bình (u=0)", "U-Attention cũ", ...
          "Cổng có dấu (γ chọn val)", "Đầu-cuối, không u", "Đầu-cuối, γ học", "Đầu-cuối, α(1−u)"];
keep = ismember(order, unique(T.variant));
order = order(keep); labels = labels(keep);
units = unique(T.unit);
mets = ["auroc", "auprc", "f1", "brier", "nll", "ece"];

% ma trận [đơn vị x phương án] cho từng chỉ số
M = struct();
for m = mets
    A = nan(numel(units), numel(order));
    for i = 1:numel(units)
        for j = 1:numel(order)
            r = T(T.unit == units(i) & T.variant == order(j), :);
            if height(r) == 1, A(i, j) = r.(m); end
        end
    end
    M.(m) = A;
end

% bảng trung bình ± SD
S = table('Size', [numel(order), numel(mets)], 'VariableTypes', repmat("string", 1, numel(mets)), ...
          'VariableNames', cellstr(mets), 'RowNames', cellstr(labels));
for m = mets
    mu = mean(M.(m), 1, 'omitnan'); sd = std(M.(m), 0, 1, 'omitnan');
    S.(m) = compose("%.4f ± %.4f", mu', sd');
end
fprintf('\n== Trung bình ± SD trên %d %s\n', numel(units), MODE);
disp(S);
writetable(S, fullfile(resDir, "so_sanh_" + MODE + "_matlab.csv"), 'WriteRowNames', true);

%% ---------------- So sánh theo cặp ----------------
pairs = ["e2e_learn_mc", "e2e_u0_mc"; "e2e_learn_mc", "gamma_0"; "e2e_learn_mc", "det"; ...
         "e2e_hard_mc", "e2e_u0_mc"; "signed_sel", "gamma_0"; "uatt_hard", "gamma_0"; "gamma_0", "det"];
hasStats = exist('signrank', 'file') == 2;
fprintf('\n== So sánh theo cặp (AUROC; Brier)\n');
fprintf('%-30s %10s %8s %10s %10s %8s\n', 'Cặp', 'ΔAUROC', 'thắng', 'p(AUROC)', 'ΔBrier', 'thắng');
P = strings(0, 1); dA = []; wA = []; pA = []; dB = []; wB = [];
for k = 1:size(pairs, 1)
    a = find(order == pairs(k, 1)); b = find(order == pairs(k, 2));
    if isempty(a) || isempty(b), continue; end
    da = M.auroc(:, a) - M.auroc(:, b);  db = M.brier(:, a) - M.brier(:, b);
    p = NaN;
    if hasStats && sum(~isnan(da)) >= 5 && any(da ~= 0), p = signrank(da); end
    fprintf('%-30s %+10.4f %5d/%-2d %10.4f %+10.4f %5d/%-2d\n', pairs(k,1) + " − " + pairs(k,2), ...
        mean(da, 'omitnan'), sum(da > 0), sum(~isnan(da)), p, mean(db, 'omitnan'), sum(db < 0), sum(~isnan(db)));
    P(end+1, 1) = pairs(k,1) + " - " + pairs(k,2); %#ok<SAGROW>
    dA(end+1, 1) = mean(da, 'omitnan'); wA(end+1, 1) = sum(da > 0); pA(end+1, 1) = p; %#ok<SAGROW>
    dB(end+1, 1) = mean(db, 'omitnan'); wB(end+1, 1) = sum(db < 0); %#ok<SAGROW>
end
writetable(table(P, dA, wA, pA, dB, wB, 'VariableNames', ...
    ["cap", "dAUROC_TB", "so_lan_thang_AUROC", "p_Wilcoxon", "dBrier_TB", "so_lan_thang_Brier"]), ...
    fullfile(resDir, "so_sanh_cap_" + MODE + "_matlab.csv"));
if ~hasStats, fprintf('(Không có Statistics Toolbox: bỏ qua p-value Wilcoxon.)\n'); end

%% ---------------- Hình ----------------
fig = figure('Color', 'w', 'Position', [80 80 1400 470]);
tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
ttl = ["(a) AUROC trên tập test (cao hơn là tốt)", "(b) Brier score (thấp hơn là tốt)"];
mm = ["auroc", "brier"];
x = 1:numel(order);
for t = 1:2
    ax = nexttile(tl); hold(ax, 'on'); box(ax, 'on'); grid(ax, 'on');
    A = M.(mm(t));
    for i = 1:size(A, 1)
        plot(ax, x, A(i, :), '-', 'Color', [0.75 0.75 0.75], 'LineWidth', 0.8);
        plot(ax, x, A(i, :), 'o', 'MarkerSize', 4, 'MarkerFaceColor', [0.35 0.35 0.35], 'MarkerEdgeColor', 'none');
    end
    errorbar(ax, x, mean(A, 1, 'omitnan'), std(A, 0, 1, 'omitnan'), 'ks', 'MarkerFaceColor', 'k', ...
        'MarkerSize', 7, 'LineWidth', 1.5, 'CapSize', 8);
    set(ax, 'XTick', x, 'XTickLabel', labels, 'XTickLabelRotation', 25, 'FontSize', 10, 'LineWidth', 1.2);
    title(ax, ttl(t), 'FontWeight', 'normal');
    xlim(ax, [0.5, numel(order) + 0.5]);
end
title(tl, sprintf('So sánh trên %d %s; đường xám nối cùng một seed/fold', numel(units), MODE), 'FontSize', 11);
exportgraphics(fig, fullfile(resDir, "so_sanh_" + MODE + "_matlab.png"), 'Resolution', 300);
exportgraphics(fig, fullfile(resDir, "so_sanh_" + MODE + "_matlab.pdf"), 'ContentType', 'vector');
fprintf('\nĐã ghi bảng và hình vào: %s\n', resDir);
