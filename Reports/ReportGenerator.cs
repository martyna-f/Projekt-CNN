using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace Projekt___testowanie_i_optymalizacja.Reports
{
    public static class ReportGenerator
    {
        private class SummaryRow
        {
            public string Experiment { get; set; } = "";
            public string Architecture { get; set; } = "";
            public string Device { get; set; } = "";
            public int BatchSize { get; set; }
            public int ImageSize { get; set; }
            public int Epochs { get; set; }
            public double BestValAccuracy { get; set; }
            public double BestValLoss { get; set; }
            public double BestF1 { get; set; }
            public double TotalTrainSeconds { get; set; }
            public double TotalEpochSeconds { get; set; }
        }

        public static void Generate(string resultsPath, string reportsPath)
        {
            Directory.CreateDirectory(reportsPath);

            var rows = new List<SummaryRow>();

            if (!Directory.Exists(resultsPath))
            {
                Console.WriteLine("Brak folderu Results – pomijam generowanie raportu.");
                return;
            }

            foreach (var expDir in Directory.GetDirectories(resultsPath))
            {
                string csvPath = Path.Combine(expDir, "training_epochs.csv");
                if (!File.Exists(csvPath))
                    continue;

                var lines = File.ReadAllLines(csvPath)
                    .Skip(1) 
                    .Where(l => !string.IsNullOrWhiteSpace(l))
                    .ToList();

                if (lines.Count == 0)
                    continue;

                var parsed = lines.Select(line => line.Split(',')).ToList();
                var best = parsed
                    .OrderByDescending(p => ParseDouble(p[13]))
                    .First();

                rows.Add(new SummaryRow
                {
                    Experiment = best[0],
                    Architecture = best[1],
                    Device = best[2],
                    BatchSize = int.Parse(best[7], CultureInfo.InvariantCulture),
                    ImageSize = int.Parse(best[8], CultureInfo.InvariantCulture),
                    Epochs = parsed.Count,
                    BestValAccuracy = ParseDouble(best[13]),
                    BestValLoss = ParseDouble(best[12]),
                    BestF1 = ParseDouble(best[16]),
                    TotalTrainSeconds = parsed.Sum(p => ParseDouble(p[17])),
                    TotalEpochSeconds = parsed.Sum(p => ParseDouble(p[19]))
                });
            }

            var csvSb = new StringBuilder();
            csvSb.AppendLine("experiment,architecture,device,batch_size,image_size,epochs,best_val_accuracy,best_val_loss,best_f1,total_train_seconds,total_epoch_seconds");
            foreach (var r in rows)
            {
                csvSb.AppendLine(string.Join(",",
                    r.Experiment,
                    r.Architecture,
                    r.Device,
                    r.BatchSize,
                    r.ImageSize,
                    r.Epochs,
                    r.BestValAccuracy.ToString("F2", CultureInfo.InvariantCulture),
                    r.BestValLoss.ToString("F4", CultureInfo.InvariantCulture),
                    r.BestF1.ToString("F4", CultureInfo.InvariantCulture),
                    r.TotalTrainSeconds.ToString("F2", CultureInfo.InvariantCulture),
                    r.TotalEpochSeconds.ToString("F2", CultureInfo.InvariantCulture)
                ));
            }
            string summaryCsvPath = Path.Combine(reportsPath, "summary.csv");
            File.WriteAllText(summaryCsvPath, csvSb.ToString());

            var md = new StringBuilder();
            md.AppendLine("# Raport zbiorczy – testowanie i optymalizacja sieci CNN");
            md.AppendLine();
            md.AppendLine($"Wygenerowano: {DateTime.Now:yyyy-MM-dd HH:mm:ss}");
            md.AppendLine();
            md.AppendLine("| Eksperyment | Architektura | Urządzenie | Batch | Obraz | Epoki | Najlepsze Val Acc | Val Loss | F1 | Czas treningu [s] |");
            md.AppendLine("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |");

            foreach (var r in rows)
            {
                md.AppendLine(
                    $"| {r.Experiment} | {r.Architecture} | {r.Device} | {r.BatchSize} | {r.ImageSize}x{r.ImageSize} | {r.Epochs} | {r.BestValAccuracy:F2}% | {r.BestValLoss:F4} | {r.BestF1:F4} | {r.TotalTrainSeconds:F2} |"
                );
            }

            string reportMdPath = Path.Combine(reportsPath, "report.md");
            File.WriteAllText(reportMdPath, md.ToString());

            Console.WriteLine($"\nRaport wygenerowany:\n - {summaryCsvPath}\n - {reportMdPath}");
        }

        private static double ParseDouble(string value)
        {
            return double.Parse(value, CultureInfo.InvariantCulture);
        }
    }
}
