function [x, info] = gauss_model(A, b, B, P)
% GAUSS_MODEL  Последовательная модель алгоритма из параллельных реализаций.
%
%   [x, info] = gauss_model(A, b)          % блок обратного хода B = 64
%   [x, info] = gauss_model(A, b, B, P)    % P - число исполнителей для подсчёта обменов
%
% Повторяет вычисления C- и Python-версий:
%   * прямой ход с выбором главного элемента по столбцу; при равных |a_ik|
%     берётся строка с меньшим исходным номером;
%   * строки не переставляются: порядок ведущих строк хранится в piv;
%   * матрица считается вырожденной, если max|a_ik| <= n*eps*max|a_ij|;
%   * обратный ход блоками по B строк.
% Строка r принадлежит исполнителю mod(r-1, P). Модель считает, сколько
% данных пришлось бы переслать в MPI-версии и сколько строк обновляет
% каждый исполнитель (баланс нагрузки).
%
% info.singular, info.step - вырожденность и шаг, где она обнаружена
% info.piv                 - порядок ведущих строк
% info.bcast_doubles       - объём рассылок ведущих строк (чисел double)
% info.work                - число обновлённых элементов у каждого исполнителя

if nargin < 3, B = 64; end
if nargin < 4, P = 1; end
n = size(A, 1);
M = [A, b(:)];                       % расширенная матрица
tol = n * eps * max(abs(A(:)));
used = false(n, 1);
piv = zeros(n, 1);
owner = mod((0:n-1).', P);           % владелец строки
info = struct('singular', false, 'step', 0, 'piv', [], ...
              'bcast_doubles', 0, 'work', zeros(P, 1));
x = [];

% ---------------- прямой ход
for k = 1:n
    act = find(~used);               % активные строки по возрастанию номера
    [v, idx] = max(abs(M(act, k)));  % первый максимум = меньший номер строки
    if ~(v > tol)
        info.singular = true;
        info.step = k;
        return;
    end
    p = act(idx);
    piv(k) = p;
    used(p) = true;
    rest = act(act ~= p);
    l = M(rest, k) / M(p, k);
    M(rest, k+1:end) = M(rest, k+1:end) - l * M(p, k+1:end);
    info.bcast_doubles = info.bcast_doubles + (n - k + 2);
    cnt = accumarray(owner(rest) + 1, 1, [P 1]);
    info.work = info.work + cnt * (n - k + 1);
end

% ---------------- обратный ход блоками
x = zeros(n, 1);
for k1 = n:-B:1
    k0 = max(1, k1 - B + 1);
    m = k1 - k0 + 1;
    T = M(piv(k0:k1), [k0:k1, n+1]); % диагональный блок + правые части
    xb = zeros(m, 1);
    for i = m:-1:1
        s = T(i, i+1:m) * xb(i+1:m);
        xb(i) = (T(i, m+1) - s) / T(i, i);
    end
    x(k0:k1) = xb;
    rows = piv(1:k0-1);
    M(rows, n+1) = M(rows, n+1) - M(rows, k0:k1) * xb;
end
info.piv = piv;
end
