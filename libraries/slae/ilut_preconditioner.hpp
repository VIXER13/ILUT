#pragma once

#include "preconditioner_base.hpp"

#include <metamath/linear/fixed_matrix.hpp>
#include <metamath/linear/sparse_matrix.hpp>
#include <metamath/types/traits.hpp>
#include <metamath/utils/operators.hpp>

#include <map>
#include <vector>

namespace nonlocal::slae {

template<class T, std::integral I, std::integral J>
class ilut_preconditioner final : public preconditioner_base<T> {
    using typename preconditioner_base<T>::entity_t;
    using typename preconditioner_base<T>::floating_point_t;

    metamath::linear::sparse_matrix<T, I, J> _matrix;
    floating_point_t _tau;
    size_t _p;

    void compute() {
        const size_t n = _matrix.rows();
        std::map<size_t, entity_t> w;
        std::vector<std::map<size_t, entity_t>> lu_rows(n);

        for (const size_t i : std::ranges::iota_view{ 0zu, n }) {
            w.clear();

            entity_t norm = 0;
            for (const size_t s : _matrix.portrait.shifts_range(i)) { // диапазон элементов строки
                const size_t j = _matrix.portrait.indices[s];         // номера столбцов
                w[j] = _matrix.values[s];
                norm += w[j] * w[j];
            }
            norm = std::sqrt(norm) * _tau;
            for (auto& element : w) {
                const size_t k = element.first; // номер столбцап
                auto& wk = element.second;      // значение в этом столбце

                if (k >= i) {
                    break;
                }

                if (std::abs(wk) <= 2.2e-16) {
                    continue;
                }

                if (std::abs(lu_rows[k][k]) <= 2.2e-16) {
                    throw std::runtime_error{ "Zero diagonal element" };
                }
                wk /= lu_rows[k][k];
                for (auto& element : lu_rows[k]) {
                    const size_t j = element.first; // номер столбцап
                    auto& u_kj = element.second;
                    if (j > k) {
                        w[j] -= wk * u_kj;
                    }
                }
            }

            // Сортируем
            std::vector<size_t> indices;
            std::vector<size_t> remove;

            for (const auto& element : w) {

                const size_t j = element.first;
                const auto& wj = element.second;

                if (j != i) {
                    if (std::abs(wj) < norm || std::abs(wj) <= 2.2e-16) {
                        remove.push_back(j);
                    } else {
                        indices.push_back(j);
                    }
                }
            }

            // удаляем маленькие элементы
            for (const size_t j : remove) {
                w.erase(j);
            }
            // отбрасывание по p
            if (indices.size() > _p) {

                std::sort(indices.begin(), indices.end(), [&](size_t a, size_t b) { return std::abs(w[a]) > std::abs(w[b]); });

                for (size_t j = _p; j < indices.size(); j++) {
                    w.erase(indices[j]);
                }
            }

            if (std::abs(w[i]) <= 2.2e-16) {
                throw std::runtime_error{ "Invalid diagonal element" };
            }
            lu_rows[i] = std::move(w);
        }

        metamath::linear::sparse_matrix<T, I, J> lu_matrix(n, n);

        lu_matrix.portrait.shifts[0] = 0;

        for (const size_t i : std::ranges::iota_view{ 0zu, n }) {
            lu_matrix.portrait.shifts[i + 1] = lu_matrix.portrait.shifts[i] + lu_rows[i].size();
        }

        // Выделяем память
        lu_matrix.portrait.allocate_indices();
        lu_matrix.allocate_values();

        // Заполняем indices и values
        for (const size_t i : std::ranges::iota_view{ 0zu, n }) {

            size_t s = lu_matrix.portrait.shifts[i];

            for (const auto& element : lu_rows[i]) {

                lu_matrix.portrait.indices[s] = element.first;
                lu_matrix.values[s] = element.second;

                s++;
            }
        }

        _matrix = std::move(lu_matrix);
    }

  public:
    explicit ilut_preconditioner(metamath::linear::sparse_matrix<T, I, J>&& matrix, floating_point_t tau = 1e-7, size_t p = 40)
        : _matrix{ std::move(matrix) }, _tau{ tau }, _p{ p } {

        if (_matrix.rows() != _matrix.cols())
            throw std::invalid_argument{ "ILUT preconditioner requires a square matrix." };
        validate_sparse_matrix(_matrix);
        compute();
    }

    // Solves (L U) x = rhs via forward and backward substitution.
    std::vector<entity_t> solve(const std::vector<entity_t>& rhs) const override {
        if (rhs.size() != matrix().cols())
            throw std::invalid_argument{ "ILUT preconditioner requires rhs vector of the same size as the matrix." };
        // LUx = b --> Ly=b --> Ux = y

        const size_t n = _matrix.rows();
        std::vector<entity_t> y = rhs;
        // решаем Ly = b

        for (const size_t i : std::ranges::iota_view{ 0zu, rhs.size() }) {
            for (const size_t s : _matrix.portrait.shifts_range(i)) {
                if (const size_t j = _matrix.portrait.indices[s]; j < i) {
                    y[i] -= _matrix.values[s] * y[j];
                }
            }
        }
        // Ux = y

        for (const size_t i : std::ranges::iota_view{ 0zu, rhs.size() } | std::views::reverse) {
            for (const size_t s : _matrix.portrait.shifts_range(i)) {
                if (const size_t j = _matrix.portrait.indices[s]; j > i) {
                    y[i] -= _matrix.values[s] * y[j];
                }
            }
            y[i] /= _matrix(i, i);
        }
        return y;
    }

    const metamath::linear::sparse_matrix<T, I, J>& matrix() const noexcept {
        return _matrix;
    };
};

} // namespace nonlocal::slae
