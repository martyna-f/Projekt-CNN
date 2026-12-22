    namespace Projekt___testowanie_i_optymalizacja
{
    using Projekt___testowanie_i_optymalizacja.Data;
    using TorchSharp;

    internal class Program
    {
        

        static void Main(string[] args)
        {
            try
            {
                string datasetPath =
                    @"C:\Users\marty\source\repos\Projekt-CNN\Dataset";

                FoodDataset dataset = new FoodDataset(datasetPath);

                dataset.PrintStatistics();

                var samples = dataset.LoadSamples("training");

                FoodBatchLoader batchLoader =
                    new FoodBatchLoader(dataset);

                int batchSize = 4;
                int imageSize = 224;

                var batch = batchLoader.LoadBatch(
                    samples,
                    startIndex: 0,
                    batchSize: batchSize,
                    imageSize: imageSize,
                    normalize: false
                );

                using var images = batch.Images;
                using var labels = batch.Labels;

                Console.WriteLine("\n---------- BATCH TEST ----------");

                Console.WriteLine($"Batch size: {batchSize}");
                Console.WriteLine($"Rozmiar obrazu: {imageSize}x{imageSize}");

                Console.WriteLine("\nTensor obrazow:");
                Console.WriteLine(images);

                Console.WriteLine("\nTensor etykiet:");
                Console.WriteLine(labels);

                Console.WriteLine("\nLiczba batchy w training: " +
                    batchLoader.GetBatchCount(
                        "training", batchSize));

                Console.WriteLine("\nBatch Loader dziala poprawnie!");
            }
            catch (Exception ex)
            {
                Console.WriteLine("\nBLAD:");
                Console.WriteLine(ex);
            }

            Console.WriteLine("\nNacisnij dowolny klawisz...");
            Console.ReadKey();
        }
    }
}
