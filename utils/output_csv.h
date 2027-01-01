#ifndef OUTPUT_CSV_H
#define OUTPUT_CSV_H

#include <fstream>
#include <iomanip>
#include <string>
#include <vector>

namespace Output {

// visualize.py が読み込む形式 (t,i,n,nu,u,E,j) で場の値を書き出す
class CsvWriter {
public:
    explicit CsvWriter(const std::string& path)
        : ofs_(path) {
        ofs_ << std::setprecision(10);
        ofs_ << "t,i,n,nu,u,E,j\n";
    }

    // ゴーストセルを含む全セル (0 .. size-1) を書き出す
    void write_snapshot(double t,
                        const std::vector<double>& n,
                        const std::vector<double>& nu,
                        const std::vector<double>& u,
                        const std::vector<double>& E,
                        const std::vector<double>& j,
                        int size) {
        for (int i = 0; i < size; i++) {
            ofs_ << t << ','
                 << i << ','
                 << n[i] << ','
                 << nu[i] << ','
                 << u[i] << ','
                 << E[i] << ','
                 << j[i] << '\n';
        }
        ofs_.flush();
    }

private:
    std::ofstream ofs_;
};

} // namespace Output

#endif // OUTPUT_CSV_H
